import io
import json
import time
import unittest
from unittest.mock import MagicMock, patch

from ragsale.rag.agent_discovery import (QuestionIntent, Judgement, classify_question,
                                         discover_projects)

PROJECTS = [
    {'project_id': f'p{i}', 'project_name': name, 'documents': [{'document_id': f'd{i}', 'filename': f'{name}.pdf'}]}
    for i, name in enumerate(['Valve', 'Decal', 'Tray', 'Brass'], 1)
]
TEXT = {
    'p1': 'Inspection camera checks valve presence. Lighting: ring light.',
    'p2': 'Camera: BASLER acA2500-14gm used for decal position check.',
    'p3': 'Alternative cameras considered: BASLER, Hikrobot. Selected: Hikrobot MV-CB013.',
    'p4': 'ระบบใช้กล้อง Basler ace2 สำหรับตรวจแท่งทองเหลือง',
}
INTENT = QuestionIntent(intent='discovery', criterion='uses BASLER cameras', required_terms=['BASLER'],
                        search_query='BASLER camera')


def page(projects, next_offset=None, version='v1', distances=None, text=None):
    return {'ok': True, 'coverage': {'catalog_version': version, 'next_offset': next_offset},
            'projects': [{'project_id': p['project_id'], 'project_name': p['project_name'],
                          'status': 'candidates_found', 'evidence': [{
                              'source_id': 's' + p['project_id'], 'chunk_id': 's' + p['project_id'],
                              'document_id': p['documents'][0]['document_id'],
                              'filename': p['documents'][0]['filename'], 'page': 4, 'chunk_index': 0,
                              'text': (text or TEXT)[p['project_id']],
                              'distance': (distances or {}).get(p['project_id'], .3)}]}
                         for p in projects]}


def verdicts(*rows):
    return Judgement.model_validate({'verdicts': [dict(zip(('project_id', 'verdict', 'quote'), r))
                                                  for r in rows]})


NAME_TO_ID = {p['project_name']: p['project_id'] for p in PROJECTS}


# Discovery also reads every stored page for exact codes (find_text); tests never touch the
# live database, so it finds nothing unless a test sets hits itself.
_NO_EXACT_TEXT = patch('ragsale.rag.agent_discovery.find_text', return_value={})
# A Thai term found on no page makes Qwen name English spellings; tests never call Ollama.
_NO_SPELLINGS = patch('ragsale.rag.agent_discovery._english_spellings', return_value=[])


def setUpModule():
    _NO_EXACT_TEXT.start()
    _NO_SPELLINGS.start()


def tearDownModule():
    _NO_EXACT_TEXT.stop()
    _NO_SPELLINGS.stop()


def thai_in_documents(term, projects):
    """find_text for tests whose Thai term is written in the reports: some page contains it."""
    return {'p1': {'evidence': []}} if any('\u0e00' <= ch <= '\u0e7f' for ch in term) else {}


def fake_qwen(judge, seen=None):
    """Tests script Qwen with real project IDs; Qwen itself sees short keys ("P1").
    Translate both ways, as the code under test does, so tests keep checking behaviour."""
    def translate(criterion, question, batch, remaining, terms=()):
        if seen is not None:
            seen.append([e['project_id'] for e in batch])
        out = judge(criterion, question, [{**e, 'project_id': NAME_TO_ID[e['project_name']]} for e in batch],
                    remaining, terms)
        to_key = {NAME_TO_ID[e['project_name']]: e['project_id'] for e in batch}
        return Judgement(verdicts=[v.model_copy(update={'project_id': to_key.get(v.project_id, v.project_id)})
                                   for v in out.verdicts])
    return translate


class OfflineTestCase(unittest.TestCase):
    """Never the live database or Ollama, in every test of every class. Context managers, not
    patch().start(): DiscoveryTests' patch.stopall stopped the module-wide stubs, and the classes
    after it searched the live pages and asked the real Qwen for spellings (a Thai test then ran out
    of time, 2026-11-20)."""
    def setUp(self):
        self.enterContext(patch('ragsale.rag.agent_discovery.find_text', return_value={}))
        self.enterContext(patch('ragsale.rag.agent_discovery._english_spellings', return_value=[]))
        self.enterContext(patch('ragsale.rag.agent_discovery.card_evidence', return_value=[]))  # data/ cards


class DiscoveryTests(OfflineTestCase):
    def setUp(self):
        super().setUp()
        self.tool = patch('ragsale.rag.agent_discovery.execute_tool', return_value=page(PROJECTS)).start()
        self.exact = patch('ragsale.rag.agent_discovery.find_text', return_value={}).start()  # No live database.
        # Again per test: patch.stopall below also stops the module's _NO_SPELLINGS, after which a
        # Thai test called the real Ollama and, while Qwen reloaded, ran out of time (flaky).
        patch('ragsale.rag.agent_discovery._english_spellings', return_value=[]).start()
        self.cards = patch('ragsale.rag.agent_discovery.card_evidence', return_value=[]).start()
        self.judge, self.keys_seen = MagicMock(), []
        patch('ragsale.rag.agent_discovery._judge', side_effect=fake_qwen(self.judge, self.keys_seen)).start()
        self.addCleanup(patch.stopall)

    def run_discovery(self, question='Which projects use BASLER cameras?', selected=(), calls=6,
                      projects=PROJECTS, intent=INTENT):
        return discover_projects(question, intent, projects, list(selected), 3, time.monotonic() + 60, calls)

    def number_of(self, response, project_id):
        return next(s['citation'] for s in response['sources'] if s['metadata']['project_id'] == project_id)

    def test_lists_only_projects_whose_own_excerpt_is_quoted(self):
        self.judge.side_effect = lambda c, q, batch, r, terms: verdicts(*[
            (e['project_id'], 'supported' if e['project_id'] in {'p2', 'p4'} else 'not_supported',
             {'p2': 'Camera: BASLER acA2500-14gm', 'p4': 'กล้อง Basler ace2'}.get(e['project_id'], ''))
            for e in batch])
        response = self.run_discovery()
        self.assertFalse(response['insufficient_evidence'])
        self.assertIn('- Decal', response['answer'])
        self.assertIn('“Camera: BASLER acA2500-14gm”', response['answer'])
        self.assertIn('- Brass', response['answer'])
        self.assertNotIn('Valve', response['answer'])
        self.assertNotIn('- Tray', response['answer'])
        self.assertEqual({s['metadata']['project_id'] for s in response['sources']}, {'p2', 'p4'})
        self.assertEqual(response['agent_coverage']['reviewed_projects'], 4)
        self.assertEqual(response['agent_coverage']['supported_projects'], 2)

    def test_a_code_on_a_page_the_meaning_search_missed_is_found_by_exact_text(self):
        # Live 2026-10-21: "which project use IV2-G30F". Tray's search excerpt lacks the code;
        # its page 3 has it. Exact text puts that page first, and the note says every page was read.
        self.exact.return_value = {'p3': {'project_id': 'p3', 'project_name': 'Tray', 'status': 'exact_text_found',
                                          'evidence': [{'source_id': 'x3', 'chunk_id': 'x3', 'document_id': 'd3',
                                                        'filename': 'Tray.pdf', 'page': 3, 'chunk_index': 2,
                                                        'text': 'Hardware Setup\nIV2-G30F\nWorkpiece', 'distance': None}]}}
        self.judge.side_effect = lambda c, q, batch, r, terms: verdicts(*[
            (e['project_id'], 'supported' if e['project_id'] == 'p3' else 'not_supported',
             'IV2-G30F' if e['project_id'] == 'p3' else '') for e in batch])
        code = QuestionIntent(intent='discovery', criterion='use IV2-G30F', required_terms=['IV2-G30F'])
        response = self.run_discovery('which project use IV2-G30F', intent=code)
        self.assertIn('- Tray', response['answer'])
        self.assertEqual(response['sources'][0]['metadata']['page'], 3)
        self.assertEqual(self.exact.call_args.args[0], 'IV2-G30F')
        self.assertEqual(response['agent_coverage']['ruled_out_by_python'], 3)  # The others lack the code.
        self.assertIn('Exact text check: every page of all 4 projects was read for "IV2-G30F"; '
                      'it appears in 1 project.', response['answer'])

    def test_a_project_whose_file_name_holds_the_term_is_listed_though_its_pages_do_not(self):
        # 👎 2026-11-18: "Bright Circuit Test Report PCB" says "board" on every page, never "PCB".
        board = [{'project_id': 'p9', 'project_name': 'Bright Circuit Test Report PCB',
                  'documents': [{'document_id': 'd9', 'filename': 'Bright Circuit Test Report PCB.pdf'}]}]
        cover = {'source_id': 'c9', 'chunk_id': 'c9', 'document_id': 'd9', 'page': 2, 'chunk_index': 0,
                 'filename': 'Bright Circuit Test Report PCB.pdf', 'text': 'Inspect all component on the board',
                 'distance': None}
        self.judge.side_effect = lambda c, q, batch, r, terms: verdicts(*[(e['project_id'], 'not_supported', '')
                                                                          for e in batch])
        pcb = QuestionIntent(intent='discovery', criterion='about PCB', required_terms=['PCB'])
        with patch('ragsale.rag.agent_discovery.first_page', return_value=cover), \
             patch.dict(NAME_TO_ID, {'Bright Circuit Test Report PCB': 'p9'}):
            response = self.run_discovery('มีอะไรที่เกี่ยวกับ PCB บ้าง', projects=PROJECTS + board, intent=pcb)
        self.assertIn('- Bright Circuit Test Report PCB [', response['answer'])
        self.assertIn('ชื่อไฟล์มีคำว่า “PCB”', response['answer'])
        self.assertEqual(response['sources'][0]['metadata']['page'], 2)
        self.assertEqual(response['agent_coverage']['found_by_name'], 1)
        # Its own description page is quoted, and one click asks for the whole project.
        self.assertIn('ชื่อไฟล์มีคำว่า “PCB”: “Inspect all component on the board”', response['answer'])
        self.assertEqual(response['suggested_questions'],
                         [{'label': 'สรุปโปรเจค Bright Circuit Test Report PCB',
                           'question': 'สรุปโปรเจค Bright Circuit Test Report PCB'}])

    def test_a_quote_with_its_line_break_written_as_backslash_n_is_still_found(self):
        # 👎 2026-11-19: Qwen quoted "Sensor & PLC :\\nPLC process time" and Cocopure was dropped as invented.
        cocopure = {**TEXT, 'p2': 'Sensor & PLC :\nPLC process time: 50ms'}
        self.tool.return_value = page(PROJECTS, text=cocopure)
        self.judge.side_effect = lambda c, q, batch, r, terms: verdicts(*[
            (e['project_id'], 'supported', 'Sensor & PLC :\\nPLC process time') for e in batch
            if e['project_id'] == 'p2'])
        plc = QuestionIntent(intent='discovery', criterion='uses a PLC', required_terms=['PLC'])
        response = self.run_discovery('โปรเจ็คไหนใช้ PLC บ้าง ?', intent=plc)
        self.assertIn('- Decal [', response['answer'])
        self.assertIn('“Sensor & PLC : PLC process time”', response['answer'])  # Shown as one line.
        self.assertEqual(response['agent_coverage']['unverified_claims'], 0)

    def test_a_project_holding_the_asked_code_that_qwen_rejects_is_shown_apart_not_dropped(self):
        # 👎 2026-11-19: asked in Thai, Qwen rejected QVX Valve and Bolt Inspection for "PLC".
        def hit(project_id, text):
            return {'project_id': project_id, 'project_name': next(p['project_name'] for p in PROJECTS
                                                                   if p['project_id'] == project_id),
                    'evidence': [{'source_id': 'x' + project_id, 'chunk_id': 'x' + project_id,
                                  'document_id': 'd' + project_id[1:], 'filename': 'f.pdf', 'page': 9,
                                  'chunk_index': 0, 'text': text, 'distance': None}]}
        self.exact.return_value = {'p1': hit('p1', 'Interface\nPLCs using the PROFINET'),
                                   'p3': hit('p3', 'Control Box -Electrical and PLC')}
        self.judge.side_effect = lambda c, q, batch, r, terms: verdicts(*[
            (e['project_id'], 'supported' if e['project_id'] == 'p3' else 'not_supported',
             'Control Box -Electrical and PLC' if e['project_id'] == 'p3' else '') for e in batch])
        plc = QuestionIntent(intent='discovery', criterion='uses a PLC', required_terms=['PLC'])
        answer = self.run_discovery('โปรเจ็คไหนใช้ PLC บ้าง ?', intent=plc)['answer']
        listed, mentioned = answer.split('มีคำว่า “PLC” ในเอกสาร แต่ไม่ได้ยืนยันว่าใช้')
        self.assertIn('- Tray [', listed)
        self.assertNotIn('Valve', listed)
        self.assertIn('- Valve [', mentioned)
        self.assertIn('“PLCs using the PROFINET”', mentioned)
        self.assertNotIn('Tray', mentioned)

    def test_term_words_match_whole_quote_words_not_part_of_the_next_word(self):
        # 👎 2026-11-18: "PC based vision system" was taken for "PCB" and TestReportเช็คฝา was listed.
        from ragsale.rag.agent_discovery import _word_found
        self.assertFalse(_word_found('pcb', ['components', 'pc', 'based', 'vision']))
        self.assertTrue(_word_found('visionpro', ['cognex', 'vision', 'pro']))
        self.assertTrue(_word_found('bottle', ['bottles', 'inspection']))
        self.assertTrue(_word_found('pcb', ['inspecting', 'a', 'pcb']))

    def test_summary_buttons_only_for_a_short_list(self):
        self.judge.side_effect = lambda c, q, batch, r, terms: verdicts(*[
            (e['project_id'], 'supported', 'BASLER') for e in batch if e['project_id'] in {'p2', 'p3', 'p4'}])
        three = self.run_discovery()
        self.assertEqual([b['question'] for b in three['suggested_questions']],
                         ['Summarize the Brass project', 'Summarize the Decal project', 'Summarize the Tray project'])
        # Four projects: a list to read, not one to open project by project.
        self.tool.return_value = page(PROJECTS, text={**TEXT, 'p1': 'BASLER camera checks valve presence.'})
        self.judge.side_effect = lambda c, q, batch, r, terms: verdicts(*[(e['project_id'], 'supported', 'BASLER')
                                                                          for e in batch])
        self.assertNotIn('suggested_questions', self.run_discovery())

    def test_left_out_reference_documents_holding_the_term_are_listed_apart_named_ones_first(self):
        # 👎 2026-11-18: the Open eVision example "Inspecting a PCB" was dropped as a manual.
        refs = [{'project_id': f'r{i}', 'project_name': name, 'kind': 'reference',
                 'documents': [{'document_id': f'rd{i}', 'filename': f'{name}.pdf'}]}
                for i, name in enumerate(['D133ET-Using_3D_Processing_Tools', 'D151ET-3D_Example-Inspecting_a_PCB',
                                          'Hitachi_UX_Technical_Manual'], 1)]

        def hit(project_id, page):
            return {'evidence': [{'source_id': f'h{project_id}', 'chunk_id': f'h{project_id}',
                                  'document_id': 'rd' + project_id[1:], 'filename': 'x.pdf', 'page': page,
                                  'chunk_index': 0, 'text': 'PCB plane', 'distance': None}]}
        self.exact.side_effect = lambda term, projects: (
            {p['project_id']: hit(p['project_id'], 7 if p['project_id'] == 'r1' else 3)
             for p in projects if p['project_id'] in {'r1', 'r2'}})
        self.judge.side_effect = lambda c, q, batch, r, terms: verdicts(*[(e['project_id'], 'not_supported', '')
                                                                          for e in batch])
        pcb = QuestionIntent(intent='discovery', criterion='about PCB', required_terms=['PCB'])
        response = discover_projects('What is there about PCB?', pcb, PROJECTS, [], 3, time.monotonic() + 60, 6,
                                     references_left_out=3, references=refs)
        answer = response['answer']
        self.assertIn('Also in reference documents', answer)
        self.assertLess(answer.index('D151ET-3D_Example-Inspecting_a_PCB'), answer.index('D133ET'))
        self.assertNotIn('Hitachi', answer)
        self.assertIn('those holding the asked words are listed above', answer)
        self.assertEqual({s['metadata']['project_id'] for s in response['sources']}, {'r1', 'r2'})

    def test_left_out_reference_documents_are_skipped_not_read_as_a_changed_catalog(self):
        # The search pages through the whole catalog; a manual's result is dropped, not an error.
        self.tool.return_value = page(PROJECTS)
        self.judge.side_effect = lambda c, q, batch, r, terms: verdicts(*[(e['project_id'], 'not_supported', '') for e in batch])
        response = discover_projects('Which projects use BASLER cameras?', INTENT, PROJECTS[:3], [], 3,
                                     time.monotonic() + 60, 6, references_left_out=1)
        self.assertNotEqual(response.get('reason'), 'retrieval_failed')
        self.assertEqual(response['agent_coverage']['searched_projects'], 3)
        self.assertIn('1 reference documents (manuals, datasheets) were not included', response['answer'])

    def test_a_plain_number_is_not_looked_up_as_exact_text(self):
        # 👎 2026-11-19: "500,000" matched page 56 of three unrelated Open eVision manuals.
        self.judge.return_value = verdicts()
        number = QuestionIntent(intent='discovery', criterion='costs 500,000', required_terms=['500,000'])
        self.run_discovery('which projects cost 500,000?', intent=number)
        self.exact.assert_not_called()

    def test_the_rare_word_of_a_term_counts_alone(self):
        # 👎 2026-11-19: "hair detection" ruled out Test Report - Cake, which writes "2. Hair". The
        # project counts decide: "hair" is on 1 project's pages, "detection" on 8.
        counts = {'hair': 1, 'detection': 8}
        self.exact.side_effect = lambda word, projects: {f'x{i}': {} for i in range(counts.get(word, 0))}
        text = {**TEXT, 'p1': 'Scope: Cake: 1. Plastic 2. Hair'}
        self.tool.return_value = page(PROJECTS, text=text)
        self.judge.side_effect = lambda c, q, batch, r, terms: verdicts(*[
            (e['project_id'], 'supported', '2. Hair') for e in batch if e['project_id'] == 'p1'])
        intent = QuestionIntent(intent='discovery', criterion='hair detection', required_terms=['hair detection'])
        response = self.run_discovery('Is there a Hair detection project ?', intent=intent)
        self.assertIn('- Valve', response['answer'])
        # Words about as common as each other stay a phrase.
        counts.update({'deep': 11, 'learning': 12})
        intent = QuestionIntent(intent='discovery', criterion='deep learning', required_terms=['deep learning'])
        self.assertEqual(self.run_discovery('which projects use deep learning?', intent=intent)
                         ['agent_coverage']['ruled_out_by_python'], 4)

    def test_the_other_languages_spelling_is_searched_even_when_the_word_is_found(self):
        # 👎 2026-11-19: "เส้นผม" is on Nexo's page 39; Test Report - Cake writes "Hair". Asked in Thai,
        # Cake was missed.
        cake = {'project_id': 'p1', 'project_name': 'Valve', 'evidence': [
            {'source_id': 'h1', 'chunk_id': 'h1', 'document_id': 'd1', 'filename': 'f.pdf', 'page': 3,
             'chunk_index': 0, 'text': 'Cake: 1. Plastic 2. Hair', 'distance': None}]}
        self.exact.side_effect = lambda word, projects: (
            {'p1': cake} if word == 'hair' else {'p4': {'evidence': []}} if word == 'เส้นผม' else {})
        self.judge.side_effect = lambda c, q, batch, r, terms: verdicts(*[
            (e['project_id'], 'supported', '2. Hair') for e in batch if e['project_id'] == 'p1'])
        intent = QuestionIntent(intent='discovery', criterion='ตรวจสอบเส้นผม', required_terms=['เส้นผม'])
        with patch('ragsale.rag.agent_discovery._english_spellings', return_value=['hair', 'ระบบ']) as spellings:
            response = self.run_discovery('โปรเจ็คตรวจสอบเส้นผม', intent=intent)
        self.assertEqual(spellings.call_args_list[0].args[0], 'เส้นผม')
        self.assertEqual(response['agent_coverage']['other_language_spellings'], ['hair'])
        self.assertIn('- Valve', response['answer'])

    def test_a_real_but_too_short_quote_is_replaced_by_the_line_naming_the_item(self):
        # 👎 2026-11-19: Qwen quoted Cake's "ผม" (hair, 2 letters) and the project was dropped as invented.
        text = {**TEXT, 'p1': 'Defect:\nผม\n2\n\n[Additional OCR text]\nhair'}
        self.tool.return_value = page(PROJECTS, text=text)
        self.judge.side_effect = lambda c, q, batch, r, terms: verdicts(*[
            (e['project_id'], 'supported', 'ผม') for e in batch if e['project_id'] == 'p1'])
        intent = QuestionIntent(intent='discovery', criterion='hair', required_terms=['hair'])
        response = self.run_discovery('Hair project', intent=intent)
        self.assertIn('- Valve', response['answer'])
        self.assertIn('hair', response['answer'].split('- Valve')[1].split('\n')[0])
        self.assertEqual(response['agent_coverage']['unverified_claims'], 0)
        # A short quote that is on no page is still an invented one.
        self.judge.side_effect = lambda c, q, batch, r, terms: verdicts(*[
            (e['project_id'], 'supported', 'ขน') for e in batch if e['project_id'] == 'p1'])
        self.assertNotIn('- Valve', self.run_discovery('Hair project', intent=intent)['answer'])
        # So is one only OCR read from a photo: Norvia's "PLC" on a Sylvac "S_Dial PLC" gauge.
        self.tool.return_value = page(PROJECTS, text={**TEXT, 'p1': 'Onsite Video\n\n[Additional OCR text]\nDial\nPLC'})
        self.judge.side_effect = lambda c, q, batch, r, terms: verdicts(*[
            (e['project_id'], 'supported', 'PLC') for e in batch if e['project_id'] == 'p1'])
        plc = QuestionIntent(intent='discovery', criterion='uses a PLC', required_terms=['PLC'])
        self.assertNotIn('- Valve', self.run_discovery('Which projects use a PLC?', intent=plc)['answer'])

    def test_projects_close_in_meaning_without_the_word_are_judged_by_meaning_and_listed_apart(self):
        # 👎 2026-11-20: "food related" ruled out Test Report - Cake (no page says "food"), the 3rd closest.
        text = {'p1': 'SnackScan Pro — food logo inspection', 'p2': 'Cake: 1. Plastic 2. Hair',
                'p3': 'Bolt thread inspection', 'p4': 'Brass rod welding'}
        self.tool.return_value = page(PROJECTS, text=text, distances={'p1': .6, 'p2': .7, 'p3': .78, 'p4': .8})
        def judge(c, q, batch, r, terms):
            if terms:  # The main review: only Valve writes "food".
                return verdicts(*[(e['project_id'], 'supported', 'SnackScan Pro') for e in batch if e['project_id'] == 'p1'])
            self.assertTrue(c.startswith('food related. These pages never write "food"'))  # Stricter meaning review.
            return verdicts(('p2', 'supported', 'Cake: 1. Plastic'), ('p3', 'not_supported', ''),
                            ('p4', 'supported', 'invented line'))
        self.judge.side_effect = judge
        counts = {'food': 2, 'cake': 1, 'lighting': 20}
        self.exact.side_effect = lambda word, projects: {f'x{i}': {} for i in range(counts.get(word.casefold(), 0))}
        food = QuestionIntent(intent='discovery', criterion='food related', required_terms=['food'])
        response = self.run_discovery('Can you tell me about project that food related?', intent=food)
        listed, related = response['answer'].split('Related by meaning (the documents do not use the word “food”):')
        self.assertIn('- Valve', listed)
        self.assertIn('- Decal [', related)  # Cake's quote is on its page.
        self.assertNotIn('Brass', related)    # A quote on no page is still dropped.
        self.assertEqual(response['agent_coverage']['related_by_meaning'], 1)

    def test_a_quote_more_general_than_the_asked_word_is_not_a_match_by_meaning(self):
        # 2026-11-20: Qwen took "Installation of Camera & Lighting System" for backlight.
        from ragsale.rag.agent_discovery import _more_specific
        counts = {'backlight': 1, 'lighting': 20, 'installation': 8, 'camera': 32, 'food': 2, 'cake': 1,
                  'defect': 11, 'สิ่งแปลกปลอม': 4}
        self.exact.side_effect = lambda word, projects: {f'x{i}': {} for i in range(counts.get(word.casefold(), 0))}
        self.assertFalse(_more_specific('Installation of Camera & Lighting System', ['backlight'], PROJECTS, {}))
        self.assertTrue(_more_specific('Cake Inspection', ['food'], PROJECTS, {}))
        self.assertFalse(_more_specific('ทุก Defect สามารถตรวจสอบได้', ['สิ่งแปลกปลอม'], PROJECTS, {}))

    def test_a_name_written_so_on_a_page_is_matched_literally(self):
        # 2026-11-20: "Zebra Aurora" was "translated" to ซอฟต์แวร์ and "nVision-i software" listed by meaning.
        from ragsale.rag.agent_discovery import _is_name
        valve = {'p1': {'project_id': 'p1', 'project_name': 'Valve', 'evidence': [
            {'source_id': 'z1', 'chunk_id': 'z1', 'document_id': 'd1', 'filename': 'Valve.pdf', 'page': 9,
             'chunk_index': 0, 'text': 'Vision Software: Zebra Aurora DA', 'distance': None}]}}
        self.exact.side_effect = lambda term, projects: valve if term.casefold() == 'zebra aurora' else {}
        self.assertTrue(_is_name('Zebra Aurora', PROJECTS))
        self.assertFalse(_is_name('zebra aurora', PROJECTS))        # Not capitalised as a name.
        self.assertFalse(_is_name('Hair Inspection', PROJECTS))     # On no page.
        with patch('ragsale.rag.agent_discovery._english_spellings', return_value=['ซอฟต์แวร์']) as spellings:
            self.judge.side_effect = lambda c, q, batch, r, terms: verdicts()
            zebra = QuestionIntent(intent='discovery', criterion='uses Zebra Aurora', required_terms=['Zebra Aurora'])
            response = self.run_discovery('Which projects use Zebra Aurora software?', intent=zebra)
        spellings.assert_not_called()  # A name has no translation.
        self.assertEqual(response['agent_coverage']['exact_terms'], ['Zebra Aurora'])
        self.assertNotIn('meaning_reviewed', response['agent_coverage'])

    def test_a_project_card_naming_the_asked_thing_is_one_more_excerpt(self):
        # 2026-11-24: "food" - Cocopure's pages say only "ขวดกะทิ"; its card says "food and beverage".
        from ragsale.rag.project_cards import card_text
        card = {'product': 'ขวดกะทิ', 'inspects': 'label', 'industry': 'food and beverage', 'pages': [4, 5],
                'card_en': 'Riverside Foods inspects labels on coconut-milk bottles (food and beverage).',
                'card_th': 'ตรวจฉลากขวดกะทิ อุตสาหกรรมอาหารและเครื่องดื่ม'}
        entry = {'source_id': 'card:d3', 'chunk_id': 'card:d3', 'document_id': 'd3', 'filename': 'Tray.pdf',
                 'page': None, 'chunk_index': -1, 'text': card_text(card), 'distance': None, 'card': True}
        other = {**entry, 'source_id': 'card:d2', 'chunk_id': 'card:d2', 'document_id': 'd2',
                 'text': card_text({**card, 'product': 'Decal', 'industry': 'packaging',
                                    'card_en': 'Decal inspection.', 'card_th': 'ตรวจรูปลอก'})}
        self.cards.return_value = [(PROJECTS[2], entry), (PROJECTS[1], other)]
        seen = []
        self.judge.side_effect = lambda c, q, batch, r, terms: (seen.extend(batch), verdicts(*[
            (e['project_id'], 'supported', 'Industry: food and beverage') for e in batch
            if any('food' in x['text'] for x in e['excerpts'])]))[1]
        food = QuestionIntent(intent='discovery', criterion='food related', required_terms=['food'])
        response = self.run_discovery('Can you tell me about project that food related?', intent=food)
        tray = [e for e in seen if e['project_name'] == 'Tray']
        self.assertEqual(len(tray), 1)
        self.assertEqual([x['text'][:12] for x in tray[0]['excerpts']], ['Project card'])  # Its own batch.
        self.assertFalse(any(x['text'].startswith('Project card') for e in seen if e['project_name'] == 'Decal'
                             for x in e['excerpts']))  # Its card names no food.
        self.assertIn('- Tray [', response['answer'])
        self.assertEqual(response['agent_coverage']['project_cards'], 1)

    def test_exact_text_keeps_the_pages_in_memory_until_the_index_changes(self):
        from ragsale.rag import exact_search
        pages = {'ids': ['a'], 'documents': ['Camera: IV2-G30F'],
                 'metadatas': [{'document_id': 'd1', 'filename': 'Valve.pdf', 'page': 3, 'chunk_index': 0}]}
        collection = MagicMock()
        collection.count.return_value = 1
        collection.get.return_value = pages
        exact_search.forget_pages()
        self.addCleanup(exact_search.forget_pages)
        with patch.object(exact_search, 'get_collection', return_value=collection):
            for _ in range(3):
                self.assertIn('p1', exact_search.find_text('IV2-G30F', PROJECTS))
            self.assertEqual(collection.get.call_count, 1)  # Read once for three searches.
            collection.count.return_value = 2  # An upload added pages.
            exact_search.find_text('IV2-G30F', PROJECTS)
            self.assertEqual(collection.get.call_count, 2)
            exact_search.forget_pages()  # A delete.
            exact_search.find_text('IV2-G30F', PROJECTS)
            self.assertEqual(collection.get.call_count, 3)

    def test_a_card_is_judged_after_the_pages_and_never_beside_them(self):
        # 2026-11-26: beside Cake's card, qwen3:14b rejected Nexo's own page for "Hair Inspection project".
        from ragsale.rag.project_cards import card_text
        def card(document_id, project):
            text = card_text({'product': 'x', 'inspects': 'hair', 'industry': 'food', 'pages': [1],
                              'card_en': 'Hair check.', 'card_th': 'ตรวจเส้นผม'})
            return (project, {'source_id': f'card:{document_id}', 'chunk_id': f'card:{document_id}',
                              'document_id': document_id, 'filename': 'x.pdf', 'page': None, 'chunk_index': -1,
                              'text': text, 'distance': None, 'card': True})
        self.cards.return_value = [card('d1', PROJECTS[0]), card('d2', PROJECTS[1])]
        self.tool.return_value = page(PROJECTS, text={**TEXT, 'p1': 'Defect: hair 2', 'p2': 'Decal print check'})
        batches = []
        def judge(c, q, batch, r, terms):
            batches.append(batch)
            return verdicts(*[(e['project_id'], 'supported', e['excerpts'][0]['text'].split('\n')[0])
                              for e in batch if terms and any('hair' in x['text'].casefold() for x in e['excerpts'])])
        self.judge.side_effect = judge
        hair = QuestionIntent(intent='discovery', criterion='hair inspection', required_terms=['hair'])
        response = self.run_discovery('Hair Inspection project', intent=hair)
        first = batches[0]
        self.assertFalse(any(x['text'].startswith('Project card') for e in first for x in e['excerpts']))
        cards = [e['project_name'] for b in batches for e in b if e['excerpts'][0]['text'].startswith('Project card')]
        self.assertEqual(cards, ['Decal'])  # Valve's page already said "hair": its card is not judged.
        self.assertIn('- Valve [', response['answer'])
        self.assertIn('- Decal [', response['answer'])
        self.assertEqual(response['agent_coverage']['project_cards'], 1)

    def test_a_spelling_written_only_on_a_card_still_finds_the_project(self):
        # H35 2026-11-24: "รถยนต์" (car) is on no page; "automotive" is only on the cards.
        from ragsale.rag.project_cards import card_text
        card = {'product': 'Final Engine', 'inspects': 'parts', 'industry': 'automotive', 'pages': [1],
                'card_en': 'Northwind Motors inspects final engines (automotive).', 'card_th': 'ตรวจเครื่องยนต์'}
        entry = {'source_id': 'card:d1', 'chunk_id': 'card:d1', 'document_id': 'd1', 'filename': 'Valve.pdf',
                 'page': None, 'chunk_index': -1, 'text': card_text(card), 'distance': None, 'card': True}
        self.cards.return_value = [(PROJECTS[0], entry)]
        self.judge.side_effect = lambda c, q, batch, r, terms: verdicts(*[
            (e['project_id'], 'supported', 'Industry: automotive') for e in batch
            if any('automotive' in x['text'] for x in e['excerpts'])])
        intent = QuestionIntent(intent='discovery', criterion='เกี่ยวกับรถยนต์', required_terms=['รถยนต์'])
        with patch('ragsale.rag.agent_discovery._english_spellings', return_value=['car', 'automotive']):
            response = self.run_discovery('มีโปรเจคเกี่ยวกับรถยนต์บ้างไหม', intent=intent)
        self.assertEqual(response['agent_coverage']['english_spellings'], ['automotive'])  # "car": on nothing.
        self.assertIn('- Valve [', response['answer'])

    def test_a_spelling_only_a_card_writes_is_not_added_for_a_word_the_pages_write(self):
        # 2026-11-26: "กระดุม" is on pages; Qwen's spelling "closure" only on Sauce dispenser's card.
        from ragsale.rag.agent_discovery import _other_language
        from ragsale.rag.project_cards import card_text
        card = {'product': 'Sauce Cap', 'inspects': 'secure closure', 'industry': 'food', 'pages': [1],
                'card_en': 'Sauce cap closure.', 'card_th': 'ฝาซอส'}
        self.cards.return_value = [(PROJECTS[1], {'text': card_text(card)})]
        pages = {'button': {'p1': {}}}
        self.exact.side_effect = lambda term, projects: pages.get(term.casefold(), {})
        with patch('ragsale.rag.agent_discovery._english_spellings', return_value=['button', 'closure']):
            found = _other_language(['กระดุม'], 'งานตรวจกระดุม', PROJECTS, time.monotonic() + 30, to_thai=False)
        self.assertEqual(list(found), ['button'])

    def test_a_card_line_does_not_count_as_the_asked_word(self):
        from ragsale.rag.project_cards import card_body, card_text
        text = card_text({'product': 'Cap', 'inspects': 'cap', 'industry': 'packaging', 'pages': [2],
                          'card_en': 'Cap inspection.', 'card_th': 'ตรวจฝา'})
        self.assertTrue(text.startswith('Project card (written by Qwen from pages 2 of this file)'))
        self.assertNotIn('Project card', card_body(text))  # "project" in a question must not match every card.

    def test_codes_and_numbers_are_never_judged_by_meaning(self):
        # A project close in meaning to "PLC" does not use one.
        self.judge.side_effect = lambda c, q, batch, r, terms: verdicts()
        self.exact.side_effect = lambda term, projects: {}
        plc = QuestionIntent(intent='discovery', criterion='uses a PLC', required_terms=['PLC'])
        self.run_discovery('Which projects use a PLC?', intent=plc)
        self.assertTrue(all(call.args[4] for call in self.judge.call_args_list))

    def test_a_thai_question_particle_glued_to_the_term_is_dropped(self):
        from ragsale.rag.agent_discovery import _rarest_word, _thai_item
        on_pages = {'อาหาร': 1, 'กระดุม': 2, 'ฉลาก': 3, 'สินค้า': 5}
        with patch('ragsale.rag.agent_discovery.find_text',
                   side_effect=lambda w, projects: {f'x{i}': {} for i in range(on_pages.get(w, 0))}):
            projects = [{}] * 42
            self.assertEqual(_thai_item('อาหารใหม', projects), 'อาหาร')     # "อาหาร ไหม" typed as "อาหารใหม"
            self.assertEqual(_thai_item('ตรวจกระดุมไหม', projects), 'กระดุม')
            self.assertEqual(_thai_item('กระดุม', projects), 'กระดุม')
            # No page writes "ฉลากสินค้า" (product label) and no filler word surrounds it: the term stays.
            self.assertEqual(_thai_item('ฉลากสินค้า', projects), 'ฉลากสินค้า')
            # Only when its English spellings are on no page: its rarer word (3 projects, not 5).
            self.assertEqual(_rarest_word('ฉลากสินค้า', projects), 'ฉลาก')
            self.assertIsNone(_rarest_word('เค้ก', projects))

    def test_a_thai_term_on_no_page_is_searched_in_english_before_its_parts(self):
        # D10, 2026-11-24: no page writes "บาร์โค้ด" (barcode); its part "โค้ด" (code) is on a manual page
        # "ทุกครั้งที่รันโค้ด" (every time the code runs), and the reports write "barcode".
        text = {'p1': 'Read Barcode', 'p2': 'ทุกครั้งที่รันโค้ด', 'p3': 'Tray check', 'p4': 'Check barcode on box'}
        self.tool.return_value = page(PROJECTS, text=text)
        pages = {'barcode': {'p1', 'p4'}, 'โค้ด': {'p2'}}
        self.exact.side_effect = lambda term, projects: {p: {'evidence': []} for p in pages.get(term.casefold(), ())}
        self.judge.side_effect = lambda c, q, batch, r, terms: verdicts(*[
            (e['project_id'], 'supported', text[e['project_id']]) for e in batch] if terms else [])
        intent = QuestionIntent(intent='discovery', criterion='อ่านบาร์โค้ด', required_terms=['บาร์โค้ด'])
        with patch('ragsale.rag.agent_discovery._english_spellings', return_value=['barcode']):
            response = self.run_discovery('โปรเจคไหนบ้างที่อ่านบาร์โค้ด', intent=intent)
        self.assertEqual(response['agent_coverage']['english_spellings'], ['barcode'])
        self.assertNotIn('thai_items', response['agent_coverage'])
        self.assertIn('- Valve', response['answer'])
        self.assertIn('- Brass', response['answer'])
        self.assertNotIn('Decal', response['answer'])  # p2: "code", not "barcode".
        with patch('ragsale.rag.agent_discovery._english_spellings', return_value=['bar code reader']):
            response = self.run_discovery('โปรเจคไหนบ้างที่อ่านบาร์โค้ด', intent=intent)
        self.assertEqual(response['agent_coverage']['thai_items'], ['โค้ด'])  # No English on a page: the part.

    def test_ordinary_words_are_not_looked_up_as_exact_text(self):
        # Live 2026-10-21: "bottles" was looked up exactly and the note said "appears in 0
        # projects", though the reports say "Bottle"; discovery's own rules handle such words.
        self.judge.return_value = verdicts()
        word = QuestionIntent(intent='discovery', criterion='inspect bottles', required_terms=['bottles'])
        response = self.run_discovery('which projects inspect bottles?', intent=word)
        self.exact.assert_not_called()
        self.assertNotIn('Exact text check', response['answer'])

    def test_invented_quote_or_other_projects_excerpt_is_dropped(self):
        self.judge.return_value = verdicts(('p1', 'supported', 'Camera: BASLER acA1300'),  # not in text
                                           ('p3', 'supported', 'Camera: BASLER acA2500'),  # p2's text
                                           ('p2', 'supported', 'camera:  basler ACA2500-14GM!'))
        response = self.run_discovery()
        self.assertIn('- Decal', response['answer'])
        self.assertNotIn('Valve', response['answer'])
        self.assertNotIn('- Tray', response['answer'])
        # Valve never mentions BASLER, so Python rules it out before Qwen can claim it.
        self.assertEqual(response['agent_coverage']['ruled_out_by_python'], 1)
        self.assertEqual(response['agent_coverage']['unverified_claims'], 1)
        self.assertIn('1 claims were dropped', response['answer'])

    def test_python_assigns_citations_from_the_excerpt_containing_the_quote(self):
        self.judge.return_value = verdicts(('p2', 'supported', 'BASLER acA2500-14gm'))
        response = self.run_discovery()
        self.assertEqual([s['metadata']['project_id'] for s in response['sources']], ['p2'])
        self.assertIn(f"[{response['sources'][0]['citation']}]", response['answer'])

    def test_generic_category_quote_does_not_support_named_item(self):
        self.judge.return_value = verdicts(('p1', 'supported', 'Inspection camera checks valve presence'),
                                           ('p4', 'supported', 'กล้อง Basler ace2'))
        response = self.run_discovery()
        self.assertNotIn('Valve', response['answer'])
        self.assertIn('- Brass', response['answer'])
        self.assertEqual(response['agent_coverage']['ruled_out_by_python'], 1)  # Valve: no BASLER.

    def test_general_concept_question_has_no_term_requirement(self):
        intent = QuestionIntent(intent='discovery', criterion='inspects valves')
        self.judge.return_value = verdicts(('p1', 'supported', 'Inspection camera checks valve presence'))
        self.assertIn('- Valve', self.run_discovery('Which projects inspect valves?', intent=intent)['answer'])

    def test_number_condition_is_compared_by_python_not_the_model(self):
        text = {'p1': 'Inspection Match rate(%): 99.87%', 'p2': 'Inspection Match rate(%): 98%',
                'p3': 'Inspection Match rate(%): -', 'p4': 'Accuracy 96.8 percent on the test set'}
        self.tool.return_value = page(PROJECTS, text=text)
        quotes = {'p1': 'Inspection Match rate(%): 99.87%', 'p2': 'Inspection Match rate(%): 98%',
                  'p3': 'Inspection Match rate(%): -', 'p4': 'Accuracy 96.8 percent'}
        # The model calls every project supported, as qwen3:8b did with 99.87% "below 99%".
        self.judge.side_effect = lambda c, q, batch, r, terms: verdicts(*[
            (e['project_id'], 'supported', quotes[e['project_id']]) for e in batch])
        intent = QuestionIntent(intent='discovery', criterion='inspection match rate below 99%',
                                required_terms=['inspection match rate'])
        response = self.run_discovery('Which projects have an inspection match rate below 99%?', intent=intent)
        listed = response['answer'].split('Python compared')[0]
        self.assertIn('- Decal', listed)
        self.assertIn('- Brass', listed)  # "percent" is a unit too; no required term blocks it.
        self.assertNotIn('Valve', listed)
        self.assertIn('Stated values that do not meet it:\n- Valve — “Inspection Match rate(%): 99.87%”',
                      response['answer'])
        self.assertEqual({s['metadata']['project_id'] for s in response['sources']}, {'p2', 'p4'})
        coverage = response['agent_coverage']
        self.assertEqual((coverage['number_condition'], coverage['condition_not_met'],
                          coverage['no_comparable_value'], coverage['read_by_python']), ('below 99%', 1, 1, 3))
        # Lines naming the measure with a value were read by Python; only "-" went to Qwen.
        criterion, question, batch, _, terms = self.judge.call_args.args
        self.assertEqual([e['project_id'] for e in batch], ['p3'])
        self.assertIn('states its inspection match rate (documents may call it: accuracy', criterion)
        self.assertNotIn('99', criterion + question)  # The model is not asked to compare.
        self.assertEqual(terms, [])

    def test_real_quote_missing_the_item_is_replaced_by_the_excerpt_naming_it(self):
        # H8, qwen3:14b 2026-11-16: Nexo judged right for backlight, but the quote was the next
        # sentence ("…Front light"); Python quotes the same excerpt where "Backlight" is written.
        text = {**TEXT, 'p1': 'Side view setup: โดยใช้ Backlight ช่วยให้ขวดสว่าง และเลี่ยงแสงสะท้อนที่เกิดจากการใช้ Front light'}
        self.tool.return_value = page(PROJECTS, text=text)
        self.judge.return_value = verdicts(('p1', 'supported', 'และเลี่ยงแสงสะท้อนที่เกิดจากการใช้ Front light'))
        intent = QuestionIntent(intent='discovery', criterion='ใช้ไฟ backlight', required_terms=['backlight'])
        response = self.run_discovery('โปรเจคไหนบ้างที่ใช้ไฟ backlight', intent=intent)
        self.assertIn('- Valve [', response['answer'])
        self.assertIn('โดยใช้ Backlight ช่วยให้ขวดสว่าง', response['answer'])
        self.assertNotIn('“และเลี่ยง', response['answer'])  # Not the model's own quote.
        self.assertEqual(response['agent_coverage']['quotes_from_python'], 1)
        self.assertEqual(response['agent_coverage']['unverified_claims'], 0)

    def test_thai_item_with_a_generic_verb_also_matches_another_verb(self):
        # D6, qwen3:14b 2026-11-16: required term "ตรวจสิ่งแปลกปลอม"; reports write "ตรวจสอบสิ่งแปลกปลอม",
        # so Python ruled out projects that state it.
        text = {**TEXT, 'p1': '1. ตรวจสอบสิ่งแปลกปลอมบนชิ้นงาน', 'p2': 'ตรวจสอบรอยขีดข่วน'}
        self.tool.return_value = page(PROJECTS, text=text)
        self.judge.return_value = verdicts(('p1', 'supported', 'ตรวจสอบสิ่งแปลกปลอมบนชิ้นงาน'))
        intent = QuestionIntent(intent='discovery', criterion='ตรวจสิ่งแปลกปลอม', required_terms=['ตรวจสิ่งแปลกปลอม'])
        self.exact.side_effect = thai_in_documents
        response = self.run_discovery('มีโปรเจคไหนบ้างที่ตรวจสิ่งแปลกปลอม', intent=intent)
        self.assertIn('- Valve [', response['answer'])
        self.assertEqual(response['agent_coverage']['ruled_out_by_python'], 3)  # Only p1 states the item.

    def test_thai_term_written_in_no_document_is_checked_by_its_english_spellings(self):
        # Feedback 4, qwen3:14b 2026-11-16: required term "ฉลากสินค้า" (product label) is on no page;
        # the reports write "label", so Python ruled out every project.
        text = {'p1': 'Bottle label completeness inspection', 'p2': 'Sauce dispenser inspection',
                'p3': 'Product tray check', 'p4': 'Label tracking for every box'}
        self.tool.return_value = page(PROJECTS, text=text)
        pages = {'label': {'p1', 'p4'}, 'labels': {'p1', 'p2', 'p4'}}  # "labels": 3 of 4 projects.
        self.exact.side_effect = lambda term, projects: dict.fromkeys(pages.get(term.casefold(), ()), {})
        # Qwen supports everything; Python's word check decides. (The meaning review has no terms.)
        self.judge.side_effect = lambda c, q, batch, r, terms: verdicts(*[
            (e['project_id'], 'supported', text[e['project_id']]) for e in batch] if terms else [])
        intent = QuestionIntent(intent='discovery', criterion='เกี่ยวข้องกับการตรวจ ฉลากสินค้า',
                                required_terms=['ฉลากสินค้า'])
        with patch('ragsale.rag.agent_discovery._english_spellings',
                   return_value=['product', 'label', 'labels', 'decal']) as spellings:
            response = self.run_discovery('มีโปรเจ็คไหนบ้างที่เกี่ยวข้องกับการตรวจ ฉลากสินค้า', intent=intent)
        self.assertEqual([c.args[0] for c in spellings.call_args_list], ['ฉลากสินค้า'])
        coverage = response['agent_coverage']
        # "product" is generic, "labels" is in most projects, "decal" is on no page.
        self.assertEqual(coverage['english_spellings'], ['label'])
        self.assertEqual(self.judge.call_args_list[0].args[4], ['label'])  # The main review; a meaning review may follow.
        self.assertIn('- Valve', response['answer'])
        self.assertIn('- Brass', response['answer'])
        self.assertNotIn('Decal', response['answer'])  # "Sauce dispenser inspection": no label.
        self.assertNotIn('Tray', response['answer'])
        self.assertEqual(coverage['ruled_out_by_python'], 2)
        self.assertIn('จึงตรวจจากคำภาษาอังกฤษ label แทน', response['answer'])

    def test_a_verb_glued_to_a_thai_item_is_dropped_before_the_pages_are_checked(self):
        # 3 👎 2026-11-17: "งานตรวจกระดุม", "ตรวจสอบกระดุม", "งานเช็คกระดุม". The required term kept
        # the verb, no page wrote it, and the item was searched as "button" instead of "กระดุม".
        # The meaning search returns an English page; page 3 holds the Thai item.
        self.tool.return_value = page(PROJECTS, text={**TEXT, 'p2': 'Vision check Button'})
        page3 = {'source_id': 'p2-3', 'chunk_id': 'p2-3', 'document_id': 'd2', 'filename': 'Decal.pdf',
                 'page': 3, 'chunk_index': 2, 'text': 'Scope of System Item: Details กระดุม 1. หน้าลาย', 'distance': None}
        self.exact.side_effect = lambda term, projects: ({'p2': {'project_id': 'p2', 'project_name': 'Decal',
                                                                 'evidence': [page3]}} if term == 'กระดุม' else {})
        def judge(c, q, batch, r, terms):
            decal = next((e for e in batch if e['project_id'] == 'p2'), None)
            if decal is None:
                return verdicts()  # The meaning review of the projects without the word.
            self.assertEqual(decal['excerpts'][0]['page'], 3)  # The page that names the item comes first.
            return verdicts(('p2', 'supported', 'Item: Details กระดุม'))
        self.judge.side_effect = judge
        for term in ('งานตรวจกระดุม', 'ตรวจสอบกระดุม', 'งานเช็คกระดุม'):
            self.judge.reset_mock()
            intent = QuestionIntent(intent='discovery', criterion=term, required_terms=[term])
            with patch('ragsale.rag.agent_discovery._english_spellings', return_value=[]) as spellings:
                response = self.run_discovery(term, intent=intent)
            # The item is on a page, so it is not a word the documents never write; only its other-
            # language spelling is looked up, for the item, never for the glued term.
            self.assertEqual([c.args[0] for c in spellings.call_args_list], ['กระดุม'], term)
            self.assertEqual(self.judge.call_args_list[0].args[4], ['กระดุม'], term)
            self.assertIn('- Decal', response['answer'], term)
            self.assertNotIn('terms_not_in_documents', response['agent_coverage'])

    def test_an_english_quote_for_a_thai_item_is_quoted_from_the_projects_thai_page(self):
        # "ตรวจสอบกระดุม", 2026-11-17: Test Report กระดุม was judged supported with the quote "Check
        # completeness of button" from its English page; Python found the Thai item on page 3.
        text = {**TEXT, 'p2': 'Workpiece Application Check completeness of button'}
        self.tool.return_value = page(PROJECTS, text=text)
        page3 = {'source_id': 'p2-3', 'chunk_id': 'p2-3', 'document_id': 'd2', 'filename': 'Decal.pdf',
                 'page': 3, 'chunk_index': 2, 'text': 'Scope of System Item: Details กระดุม 1. หน้าลาย', 'distance': None}
        self.exact.side_effect = lambda term, projects: ({'p2': {'project_id': 'p2', 'project_name': 'Decal',
                                                                 'evidence': [page3]}} if term == 'กระดุม' else {})
        self.judge.side_effect = lambda c, q, batch, r, terms: verdicts(('p2', 'supported', 'Check completeness of button'))
        intent = QuestionIntent(intent='discovery', criterion='ตรวจสอบกระดุม', required_terms=['ตรวจสอบกระดุม'])
        response = self.run_discovery('ตรวจสอบกระดุม', intent=intent)
        self.assertIn('- Decal', response['answer'])
        self.assertIn('กระดุม', response['answer'].split('- Decal')[1])
        self.assertEqual(response['agent_coverage']['quotes_from_python'], 1)

    def test_thai_term_with_no_english_spelling_found_is_judged_by_meaning(self):
        text = {**TEXT, 'p1': 'Bottle label completeness inspection'}
        self.tool.return_value = page(PROJECTS, text=text)
        self.judge.return_value = verdicts(('p1', 'supported', 'Bottle label completeness inspection'))
        intent = QuestionIntent(intent='discovery', criterion='ตรวจฉลากสินค้า', required_terms=['ฉลากสินค้า'])
        response = self.run_discovery('มีโปรเจ็คไหนบ้างที่ตรวจ ฉลากสินค้า', intent=intent)
        self.assertIn('- Valve', response['answer'])
        self.assertEqual(response['agent_coverage']['ruled_out_by_python'], 0)
        self.assertEqual(self.judge.call_args.args[4], [])
        self.assertIn('จึงตรวจจากความหมายของข้อความแทน', response['answer'])

    def test_a_price_split_over_lines_is_read_by_python(self):
        # 👎 2026-11-19: Test Report ยา p21 writes "Price" / "720,000-880,000" / "B. (Exclude VAT)".
        text = {'p1': 'Price\n720,000-880,000\nB. (Exclude VAT)', 'p2': 'Price 560,000 B. (Exclude VAT)',
                'p3': 'Price XX0,000 B. (Exclude VAT)', 'p4': 'Price: 245,000 THB'}
        self.tool.return_value = page(PROJECTS, text=text)
        self.judge.side_effect = lambda c, q, batch, r, terms: verdicts(*[(e['project_id'], 'not_supported', '')
                                                                          for e in batch])
        intent = QuestionIntent(intent='discovery', criterion='price more than 500,000')
        response = self.run_discovery('Which project price more than 500,000', intent=intent)
        listed, compared = response['answer'].split('Python compared')
        self.assertIn('- Valve [1] — “Price 720,000-880,000 B. (Exclude VAT)”', listed)
        self.assertIn('- Decal', listed)
        self.assertNotIn('Tray', response['answer'])  # A hidden price is no value, not 0.
        self.assertIn('Brass', compared)  # 245,000 does not meet it.

    def test_a_price_on_a_page_the_search_missed_is_read_and_its_project_reviewed_first(self):
        # 2026-11-26: with 42 projects "price more than 500,000 B" ran out of time with 5 unreviewed,
        # because Qwen reviewed the projects in search order. Every page is read for the measure's words.
        text = {'p1': 'Lighting: ring light.', 'p2': 'Camera position check.', 'p3': 'Tray station.',
                'p4': 'Brass rod line.'}
        self.tool.return_value = page(PROJECTS, text=text, distances={'p1': .1, 'p2': .2, 'p3': .3, 'p4': .4})
        hit = {'source_id': 'x3', 'chunk_id': 'x3', 'document_id': 'd3', 'filename': 'Tray.pdf', 'page': 21,
               'chunk_index': 5, 'text': 'Quotation\nPrice 560,000 B. (Exclude VAT)', 'distance': None}
        quote = {**hit, 'source_id': 'x4', 'chunk_id': 'x4', 'document_id': 'd4', 'filename': 'Brass.pdf',
                 'text': 'Price: see the attached quotation'}
        self.exact.side_effect = lambda term, projects: ({'p3': {'project_id': 'p3', 'project_name': 'Tray',
                                                                 'status': 'exact_text_found', 'evidence': [hit]},
                                                          'p4': {'project_id': 'p4', 'project_name': 'Brass',
                                                                 'status': 'exact_text_found', 'evidence': [quote]}}
                                                         if term == 'price' else {})
        order = []
        self.judge.side_effect = lambda c, q, batch, r, terms: (order.extend(e['project_id'] for e in batch)
                                                                 or verdicts(*[(e['project_id'], 'not_supported', '')
                                                                               for e in batch]))
        intent = QuestionIntent(intent='discovery', criterion='price more than 500,000')
        response = self.run_discovery('Which project price more than 500,000', intent=intent)
        self.assertIn('- Tray [', response['answer'])
        self.assertIn('“Price 560,000 B. (Exclude VAT)”', response['answer'])
        self.assertEqual(response['agent_coverage']['read_by_python'], 1)
        self.assertEqual(response['agent_coverage']['measure_projects'], 2)
        self.assertIn('Every page of all 4 projects was read for "price"', response['answer'])
        self.assertNotIn('p3', order)  # Tray was read by Python: not sent to Qwen.
        self.assertEqual(order[0], 'p4')  # Brass names the price: reviewed before the closer Valve.

    def test_a_count_question_is_read_by_python(self):
        # 👎 2026-11-27 "โปรเจคไหนใช้กล้อง 2 ตัวบ้าง": with the required word "2", Cocopure's numbered list
        # "2. ตรวจสอบ…" was quoted as 2 cameras (it has 1 + 3); Suace's "1 for top view 1 for side view"
        # was missed. Lines from the stored pages.
        text = {'p1': 'Item: Details Cable Tie 1. ตรวจสอบความสมบูรณ์ของการติดฉลากขวด\n'
                      '2. ตรวจสอบความสมบูรณ์ของขวดกะทิ\nNumber of cameras: 1 camera for 1 production line '
                      '(Top View). 3 Cameras for side view.',
                'p2': 'Scope of Work Item: Details Steel: 1. Dent 2. Wrinkle\nNumber of cameras: 2 Camera',
                'p3': 'Number of camera: 1 for top view 1 for side view',
                # brass rod: the OCR copy beside the list reads "Number of camera 2"; the text says 1.
                'p4': 'Number of cameras: 1 cameras\n\n[Additional OCR text]\nNumber of camera 2\n1 cameras'}
        self.tool.return_value = page(PROJECTS, text=text)
        self.judge.side_effect = lambda c, q, batch, r, terms: verdicts(*[
            (e['project_id'], 'supported', '2. ตรวจสอบความสมบูรณ์ของขวดกะทิ') for e in batch])
        intent = QuestionIntent(intent='discovery', criterion='uses 2 cameras', required_terms=['2', 'กล้อง'])
        with patch('ragsale.rag.agent_discovery.find_pattern', return_value={}):
            response = self.run_discovery('โปรเจคไหนใช้กล้อง 2 ตัวบ้าง', intent=intent)
        listed = response['answer'].split('Python')[0]
        self.assertIn('- Decal [', listed)
        self.assertIn('“Number of cameras: 2 Camera”', listed)
        self.assertIn('- Tray [', listed)  # 1 + 1
        self.assertNotIn('Valve', listed)  # 1 + 3 = 4
        self.assertNotIn('Brass', listed)  # The OCR copy's "2" is not read.
        self.assertIn('Valve — “Number of cameras: 1 camera for 1 production line', response['answer'])
        coverage = response['agent_coverage']
        self.assertEqual((coverage['number_condition'], coverage['read_by_python']), ('กล้อง 2 ตัว', 4))
        self.judge.assert_not_called()

    def test_a_count_on_a_page_the_search_missed_is_read(self):
        # Nexo states "ใช้กล้อง 2 ตัวหน้าหลัง" on page 35 only; every page stating a count is read.
        text = {pid: 'Camera and lighting setup.' for pid in TEXT}
        self.tool.return_value = page(PROJECTS, text=text)
        hit = {'source_id': 'x4', 'chunk_id': 'x4', 'document_id': 'd4', 'filename': 'Brass.pdf', 'page': 35,
               'chunk_index': 0, 'text': 'แนวทาง\nใช้กล้อง 2 ตัวหน้าหลัง', 'distance': None}
        self.judge.side_effect = lambda c, q, batch, r, terms: verdicts(*[
            (e['project_id'], 'supported', 'Camera and lighting setup.') for e in batch])
        intent = QuestionIntent(intent='discovery', criterion='uses more than 1 camera', required_terms=['กล้อง'])
        found = {'p4': {'project_id': 'p4', 'project_name': 'Brass', 'status': 'exact_text_found', 'evidence': [hit]}}
        with patch('ragsale.rag.agent_discovery.find_pattern', return_value=found) as find:
            response = self.run_discovery('โปรเจคไหนใช้กล้องมากกว่า 1 ตัวบ้าง', intent=intent)
        self.assertTrue(find.call_args.args[0].search('Number of cameras: 3 cameras'))
        listed = response['answer'].split('Python')[0]
        self.assertIn('- Brass [', listed)
        self.assertIn('“ใช้กล้อง 2 ตัวหน้าหลัง”', listed)
        for name in ('Valve', 'Decal', 'Tray'):  # Quotes without a count are dropped.
            self.assertNotIn(name, listed)
        criterion = self.judge.call_args.args[0]
        self.assertIn('how many cameras', criterion)
        self.assertNotIn('more than', criterion)  # The model is not asked to compare.

    def test_a_number_alone_is_not_the_asked_word(self):
        # The required word "2" let any page with a numbered list pass the word rule (👎 2026-11-27).
        text = {'p1': 'Item: 1. ตรวจสอบฉลาก 2. ตรวจสอบขวด', 'p2': 'Inspects 2 sides of the decal.',
                'p3': 'Tray station.', 'p4': 'Brass rod line.'}
        self.tool.return_value = page(PROJECTS, text=text)
        self.judge.side_effect = lambda c, q, batch, r, terms: verdicts(*[
            (e['project_id'], 'supported', text[e['project_id']]) for e in batch])
        intent = QuestionIntent(intent='discovery', criterion='inspects 2 sides', required_terms=['2', 'sides'])
        response = self.run_discovery('Which projects inspect 2 sides?', intent=intent)
        listed = response['answer'].split('Related by meaning')[0]
        self.assertIn('- Decal [', listed)
        self.assertNotIn('Valve', listed)  # Ruled out by Python: its page never writes "sides".
        self.assertEqual(response['agent_coverage']['ruled_out_by_python'], 3)

    def test_criterion_without_a_quantity_takes_it_from_the_question(self):
        # H14, qwen3:14b 2026-11-16: criterion "faster than 1 second per piece" named no quantity,
        # so Python could not read "Process T/Time: 0.3 sec/ea" and Qwen missed it.
        text = {'p1': 'Process T/Time: 0.3 sec/ea', 'p2': 'Process T/Time: 2 sec/ea',
                'p3': 'Process T/Time ตรวจสอบความเร็วการผลิต\nFacility inspection time: 0.3 sec for top view',
                'p4': 'Process T/Time: 25 pcs/min\ninspection time: 0.8 sec'}
        self.tool.return_value = page(PROJECTS, text=text)
        # The model reads inspection times as cycle times, as qwen3:14b did for Suace and ยา.
        self.judge.side_effect = lambda c, q, batch, r, terms: verdicts(*[
            (e['project_id'], 'supported', {'p3': 'Facility inspection time: 0.3 sec for top view',
                                            'p4': 'inspection time: 0.8 sec'}.get(e['project_id'], ''))
            for e in batch])
        intent = QuestionIntent(intent='discovery', criterion='faster than 1 second per piece')
        response = self.run_discovery('Which projects have a process cycle time faster than 1 second per piece?',
                                      intent=intent)
        listed = response['answer'].split('Python compared')[0]
        self.assertIn('- Valve', listed)  # 0.3 sec/ea, read by Python.
        self.assertNotIn('Decal', listed)  # 2 sec/ea does not meet it.
        self.assertNotIn('Tray', listed)  # Only an inspection time is stated.
        self.assertNotIn('Brass', listed)  # 25 pcs/min = 2.4 s; its 0.8 s is the inspection time.
        self.assertEqual(response['agent_coverage']['read_by_python'], 3)  # Only Tray went to the model.
        self.assertIn('states its cycle time (documents may call it:', self.judge.call_args.args[0])

    def test_accuracy_question_finds_match_rate_lines_without_the_model(self):
        # Live 2026-10-15: asked for accuracy, Qwen called "Inspection Match rate" lines unclear.
        text = {'p1': 'Scope of Work\nInspection Match rate(%): 99.87%\nNumber of cameras: 2',
                'p2': 'Inspection Match rate (%): 98%', 'p3': 'image detection accuracy: 85.1 % @',
                'p4': 'Camera: BASLER, no rates stated'}
        self.tool.return_value = page(PROJECTS, text=text)
        self.judge.side_effect = lambda c, q, batch, r, terms: verdicts(*[(e['project_id'], 'unclear', '') for e in batch])
        intent = QuestionIntent(intent='discovery', criterion='accuracy more than 90 %', required_terms=['accuracy'])
        response = self.run_discovery('Can you tell me all of the project that accuracy more than 90 % ?', intent=intent)
        listed = response['answer'].split('Python compared')[0]
        self.assertIn('- Valve [1] — “Inspection Match rate(%): 99.87%”', listed)
        self.assertIn('- Decal', listed)
        self.assertNotIn('Tray', listed)  # 85.1% is listed as not meeting it.
        self.assertIn('- Tray — “image detection accuracy: 85.1 % @”', response['answer'])
        self.assertEqual([e['project_id'] for e in self.judge.call_args.args[2]], ['p4'])
        query = self.tool.call_args.args[1]['query']
        self.assertIn('inspection match rate', query)  # Searched with every wording.

    def test_a_project_stating_both_wordings_is_judged_by_the_users_word(self):
        # Nexo states "Inspection Match rate(%): 99.87%" and "Image detection accuracy: 96%".
        text = {p['project_id']: 'Inspection Match rate(%): 99.87%\nImage detection accuracy: 96.000 % @' for p in PROJECTS}
        self.tool.return_value = page(PROJECTS[:1], text=text)
        intent = QuestionIntent(intent='discovery', criterion='inspection match rate below 99%')
        response = self.run_discovery('Which projects have an inspection match rate below 99%?', intent=intent,
                                      projects=PROJECTS[:1])
        self.assertIn('do not meet it:\n- Valve — “Inspection Match rate(%): 99.87%”', response['answer'])
        intent = QuestionIntent(intent='discovery', criterion='accuracy below 99%')
        response = self.run_discovery('Which projects have accuracy below 99%?', intent=intent, projects=PROJECTS[:1])
        self.assertIn('- Valve [1] — “Image detection accuracy: 96.000 % @”', response['answer'])
        self.judge.assert_not_called()

    def test_qwen_sees_short_keys_and_answers_map_back(self):
        self.judge.side_effect = lambda c, q, batch, r, terms: verdicts(
            *[(e['project_id'], 'supported', 'Camera: BASLER acA2500-14gm') for e in batch if e['project_id'] == 'p2'])
        response = self.run_discovery()
        self.assertTrue(all(key.startswith('P') and len(key) <= 4 for batch in self.keys_seen for key in batch))
        self.assertEqual({s['metadata']['project_id'] for s in response['sources']}, {'p2'})

    def test_items_absent_from_a_projects_excerpts_are_ruled_out_before_qwen(self):
        self.judge.return_value = verdicts()
        response = self.run_discovery()
        # Only p2 (BASLER), p3 (BASLER as an alternative) and p4 (Basler) mention the item.
        self.assertEqual(sorted(e['project_id'] for e in self.judge.call_args.args[2]), ['p2', 'p3', 'p4'])
        self.assertEqual(response['agent_coverage']['ruled_out_by_python'], 1)
        self.assertIn('1 ruled out by Python', response['answer'])

    def test_plural_term_finds_the_singular_in_the_report(self):
        text = {**TEXT, 'p1': 'Defected Bottle Inspection test report'}
        self.tool.return_value = page(PROJECTS, text=text)
        self.judge.side_effect = lambda c, q, batch, r, terms: verdicts(
            *[(e['project_id'], 'supported', 'Defected Bottle Inspection') for e in batch if e['project_id'] == 'p1'])
        intent = QuestionIntent(intent='discovery', criterion='inspects bottles', required_terms=['bottles'])
        self.assertIn('- Valve', self.run_discovery('Which projects inspect bottles?', intent=intent)['answer'])

    def test_named_item_excerpts_are_shortened_around_the_item(self):
        long_text = 'x ' * 600 + 'Camera: BASLER acA2500-14gm' + ' y' * 600
        self.tool.return_value = page(PROJECTS, text={**TEXT, 'p2': long_text})
        self.judge.return_value = verdicts(('p2', 'supported', 'Camera: BASLER acA2500-14gm'))
        response = self.run_discovery()
        sent = next(x['text'] for e in self.judge.call_args_list[0].args[2] if e['project_id'] == 'p2' for x in e['excerpts'])
        self.assertLess(len(sent), 700)
        self.assertIn('- Decal', response['answer'])  # The quote is still checked on the full excerpt.

    def test_no_support_is_reported_without_claiming_absence(self):
        self.judge.return_value = verdicts()
        response = self.run_discovery()
        self.assertTrue(response['insufficient_evidence'])
        self.assertEqual(response['reason'], 'no_supported_projects')
        self.assertIn('does not prove that no project matches', response['answer'])
        self.assertEqual(response['sources'], [])

    def test_thai_question_gets_thai_answer_and_coverage(self):
        self.judge.return_value = verdicts()
        response = self.run_discovery('กล้อง BASLER ใช้ใน project ไหนบ้าง')
        self.assertIn('ไม่ได้พิสูจน์', response['answer'])
        self.assertIn('ค้นหาแล้ว 4/4', response['answer'])

    def test_python_follows_every_catalog_page_with_version(self):
        self.tool.side_effect = [page(PROJECTS[:2], next_offset=2), page(PROJECTS[2:])]
        self.judge.return_value = verdicts()
        response = self.run_discovery()
        self.assertEqual(self.tool.call_count, 2)
        name, args = self.tool.call_args.args
        self.assertEqual(name, 'search_all_projects')
        self.assertEqual((args['offset'], args['catalog_version']), (2, 'v1'))
        self.assertIn('BASLER camera', args['query'])  # Original question plus Qwen's retrieval query.
        self.assertIn('Which projects use BASLER cameras?', args['query'])
        self.assertTrue(response['agent_coverage']['search_complete'])
        self.assertEqual(response['agent_coverage']['searched_projects'], 4)

    def test_selected_scope_never_searches_whole_catalog(self):
        self.tool.side_effect = lambda name, args: page([p for p in PROJECTS if p['project_id'] in
                                                         args.get('project_ids', [args.get('project_id')])])
        self.judge.return_value = verdicts()
        self.run_discovery(selected=['p1', 'p2'], projects=PROJECTS[:2])
        self.assertEqual(self.tool.call_args.args[0], 'compare_projects')
        self.run_discovery(selected=['p3'], projects=PROJECTS[2:3])
        self.assertEqual(self.tool.call_args.args[0], 'search_project')

    def test_closest_projects_reviewed_first_and_unreviewed_are_reported(self):
        long_text = {k: v + ' ' + 'x' * 8000 for k, v in TEXT.items()}
        self.tool.return_value = page(PROJECTS, distances={'p3': .1, 'p1': .2, 'p4': .3, 'p2': .4}, text=long_text)
        self.judge.return_value = verdicts()
        # No named item: nothing is ruled out or shortened, so the call budget decides.
        intent = QuestionIntent(intent='discovery', criterion='inspects parts')
        response = self.run_discovery('Which projects inspect parts?', calls=2, intent=intent)
        reviewed = [e['project_id'] for call in self.judge.call_args_list for e in call.args[2]]
        self.assertEqual(reviewed[0], 'p3')
        self.assertNotIn('p2', reviewed)
        self.assertGreater(response['agent_coverage']['unreviewed_projects'], 0)
        self.assertIn('were not reviewed', response['answer'])

    def test_project_skipped_by_qwen_is_reviewed_again_once(self):
        self.judge.side_effect = [verdicts(('p1', 'not_supported', '')),
                                  verdicts(('p2', 'supported', 'Camera: BASLER acA2500-14gm')), verdicts()]
        response = self.run_discovery()
        self.assertEqual([e['project_id'] for e in self.judge.call_args_list[1].args[2]], ['p2', 'p3', 'p4'])
        self.assertEqual(self.judge.call_count, 2)  # No second retry of the retry.
        self.assertIn('- Decal', response['answer'])
        self.assertEqual(response['agent_coverage']['reviewed_projects'], 2)
        self.assertEqual(response['agent_coverage']['unreviewed_projects'], 2)

    def test_retrieval_failure_is_not_absence(self):
        self.tool.return_value = {'ok': False, 'error': {'code': 'retrieval_failed', 'message': 'x'}}
        response = self.run_discovery()
        self.assertEqual(response['reason'], 'retrieval_failed')
        self.assertIn('does not mean no matching project', response['answer'])
        self.judge.assert_not_called()


class LanguageAndTermTests(OfflineTestCase):
    def test_answer_language_follows_majority_script(self):
        from ragsale.rag.agent_discovery import is_thai
        self.assertFalse(is_thai('Compare the price of Tray Checker and Test Report ยา'))
        self.assertTrue(is_thai('เปรียบเทียบจำนวนกล้องของ ACME กับ Test Report ยา'))
        self.assertTrue(is_thai('ราคาเท่าไหร่'))

    def test_multi_word_term_matches_words_in_any_spacing(self):
        intent = QuestionIntent(intent='discovery', criterion='uses Cognex VisionPro', required_terms=['Cognex VisionPro'])
        projects = PROJECTS[:1]
        text = {'p1': 'Cognex Vision S/W Vision Pro'}
        with patch('ragsale.rag.agent_discovery.execute_tool', return_value=page(projects, text=text)), \
             patch('ragsale.rag.agent_discovery._judge', side_effect=fake_qwen(MagicMock(return_value=verdicts(('p1', 'supported', 'Cognex Vision S/W Vision Pro'))))):
            response = discover_projects('Which projects use Cognex VisionPro?', intent, projects, [], 3,
                                         time.monotonic() + 60, 6)
        self.assertIn('- Valve', response['answer'])


class TermBoundaryTests(OfflineTestCase):
    def test_required_term_must_start_a_word(self):
        intent = QuestionIntent(intent='discovery', criterion='ACME', required_terms=['ACME'])
        projects = PROJECTS[:2]
        text = {'p1': 'Customer: ACME APPLIANCES (THAILAND) LTD.', 'p2': 'Tool failed TACME! 55.20ms'}
        with patch('ragsale.rag.agent_discovery.execute_tool', return_value=page(projects, text=text)), \
             patch('ragsale.rag.agent_discovery._judge', side_effect=fake_qwen(MagicMock(return_value=verdicts(
                 ('p1', 'supported', 'ACME APPLIANCES (THAILAND) LTD.'), ('p2', 'supported', 'TACME!'))))):
            response = discover_projects('Which projects mention ACME?', intent, projects, [], 3,
                                         time.monotonic() + 60, 6)
        self.assertIn('- Valve', response['answer'])
        self.assertNotIn('- Decal', response['answer'])
        # "TACME!" does not start a word with ACME, so Python rules it out before Qwen.
        self.assertEqual(response['agent_coverage']['ruled_out_by_python'], 1)

    def test_thai_required_term_is_found_inside_unspaced_thai(self):
        intent = QuestionIntent(intent='discovery', criterion='ตรวจสิ่งแปลกปลอม', required_terms=['สิ่งแปลกปลอม'])
        projects = PROJECTS[:1]
        text = {'p1': 'ตรวจสอบสิ่งแปลกปลอมบนชิ้นงาน(จุด>0.8mm) 70%'}
        with patch('ragsale.rag.agent_discovery.execute_tool', return_value=page(projects, text=text)), \
             patch('ragsale.rag.agent_discovery.find_text', side_effect=thai_in_documents), \
             patch('ragsale.rag.agent_discovery._judge', side_effect=fake_qwen(MagicMock(return_value=verdicts(
                 ('p1', 'supported', 'ตรวจสอบสิ่งแปลกปลอมบนชิ้นงาน(จุด>0.8mm) 70%'))))):
            response = discover_projects('มีโปรเจคไหนบ้างที่ตรวจสิ่งแปลกปลอม', intent, projects, [], 3,
                                         time.monotonic() + 60, 6)
        self.assertIn('- Valve', response['answer'])


class MixedTermTests(OfflineTestCase):
    def test_latin_part_of_a_mixed_thai_term_also_counts(self):
        # Live H8: Qwen made "ไฟ backlight" required; Nexo writes "ใช้ Backlight ช่วยให้ขวดสว่าง".
        intent = QuestionIntent(intent='discovery', criterion='ใช้ไฟ backlight', required_terms=['ไฟ backlight'])
        projects = PROJECTS[:2]
        text = {'p1': 'ดำ โดยใช้ Backlight ช่วยให้ขวดสว่าง', 'p2': 'Lighting: white ring light'}
        with patch('ragsale.rag.agent_discovery.execute_tool', return_value=page(projects, text=text)), \
             patch('ragsale.rag.agent_discovery._judge', side_effect=fake_qwen(MagicMock(return_value=verdicts(
                 ('p1', 'supported', 'ใช้ Backlight ช่วยให้ขวดสว่าง')))) ):
            response = discover_projects('โปรเจคไหนบ้างที่ใช้ไฟ backlight', intent, projects, [], 3,
                                         time.monotonic() + 60, 6)
        self.assertIn('- Valve', response['answer'])
        self.assertEqual(response['agent_coverage']['ruled_out_by_python'], 1)  # Ring light only.


class ClassificationTests(OfflineTestCase):
    def classify(self, question, content):
        body = {'message': {'content': json.dumps(content)}}
        with patch('urllib.request.urlopen', return_value=io.BytesIO(json.dumps(body).encode())):
            return classify_question(question, [], 30)

    def test_project_names_must_be_written_by_the_user(self):
        result = self.classify('กล้อง BASLER ใช้ใน project ไหนบ้าง', {
            'intent': 'discovery', 'criterion': 'BASLER', 'required_terms': ['BASLER'],
            'project_names': [f'Catalog project {i}' for i in range(10)], 'aspects': []})
        self.assertEqual(result.project_names, [])
        result = self.classify('Compare valve inspection and brass rod', {
            'intent': 'comparison', 'project_names': ['QVX_Valve Inspection', 'brass rod', 'Tray Checker']})
        self.assertEqual(result.project_names, ['QVX_Valve Inspection', 'brass rod'])

    def test_aspect_queries_pair_with_aspects_and_fall_back(self):
        result = self.classify('เปรียบเทียบจำนวนกล้องและราคา', {
            'intent': 'comparison', 'aspects': ['จำนวนกล้อง', 'ราคา'], 'aspect_queries': ['จำนวนกล้อง number of cameras']})
        self.assertEqual(result.aspect_queries, ['จำนวนกล้อง number of cameras', 'ราคา'])

    def test_answer_words_are_trimmed_and_bounded(self):
        result = self.classify('What equipment did Acme project use?', {
            'intent': 'scoped_question', 'answer_words': [' camera ', 'x', 'lens'] + [f'w{i}' for i in range(10)]})
        self.assertEqual(result.answer_words[:2], ['camera', 'lens'])
        self.assertEqual(len(result.answer_words), 8)

    def test_name_words_written_apart_count_except_in_discovery(self):
        from ragsale.rag.agent_discovery import _written_by_user
        meslinker = 'Concept Design - BlueLeaf Engineering - DataBridge'
        question = 'ปัญหาของลูกค้าในโปรเจค Data Bridge มีอะไรบ้าง'
        self.assertTrue(_written_by_user(meslinker, question, glued=True))
        self.assertFalse(_written_by_user(meslinker, question))
        scoped = self.classify(question, {'intent': 'scoped_question', 'project_names': [meslinker]})
        self.assertEqual(scoped.project_names, [meslinker])
        # In a "which projects" question, "bar code" is the topic, not the file "Logo & barcode_SQT".
        topic = self.classify('Which projects use bar code?', {
            'intent': 'discovery', 'criterion': 'uses bar code', 'project_names': ['Logo & barcode_SQT']})
        self.assertEqual(topic.project_names, [])

    def test_catalog_name_needs_half_its_distinctive_words_in_the_question(self):
        from ragsale.rag.agent_discovery import _written_by_user
        self.assertFalse(_written_by_user('Concept Design- PQR-Deltaco check measure scope',
                                          'Which projects read or check barcodes?'))
        self.assertTrue(_written_by_user('ACME AUTO LABEL INSPECTION-REVISE1', 'What equipment did Acme project use?'))
        self.assertTrue(_written_by_user('QVX_Valve Inspection', 'Valve inspection มี field of view เท่าไหร่'))
        self.assertTrue(_written_by_user('Cocopure_Riverside rev1', 'What is the Cocopure cycle time?'))
        self.assertTrue(_written_by_user('Test Report ยา', 'Test Report ยา ราคาเท่าไหร่'))

    def test_required_terms_must_be_anchored_in_the_question(self):
        thai = self.classify('กล้อง BASLER ใช้ใน project ไหนบ้าง', {
            'intent': 'discovery', 'criterion': 'ใช้กล้อง BASLER', 'required_terms': ['BASLER', 'บาสเลอร์']})
        self.assertEqual(thai.required_terms, ['BASLER', 'บาสเลอร์'])
        invented = self.classify('Which projects inspect food packaging?', {
            'intent': 'discovery', 'criterion': 'food packaging', 'required_terms': ['Cognex']})
        self.assertEqual(invented.required_terms, [])
        value = self.classify('What is the accuracy of the BASLER camera?', {
            'intent': 'ambiguous_question', 'required_terms': ['BASLER']})
        self.assertEqual(value.required_terms, [])

    def test_a_superlative_with_a_quantity_becomes_a_ranking(self):
        # Live 2026-10-20: "BASLER and highest accuracy" needs two facts and an order.
        r = self.classify('Which project using BASLER CAMERA and has the Highest accuracy ?', {
            'intent': 'discovery', 'criterion': 'using BASLER CAMERA', 'rank_by': 'accuracy', 'required_terms': ['BASLER']})
        self.assertEqual((r.criterion, r.rank_by), ('using BASLER CAMERA', 'accuracy'))
        # Qwen left the order inside the condition: Python takes it out.
        r = self.classify('Which project has the highest accuracy?', {'intent': 'discovery', 'criterion': 'highest accuracy'})
        self.assertEqual((r.criterion, r.rank_by), ('', 'accuracy'))
        r = self.classify('โปรเจคไหนใช้กล้อง BASLER และมีความแม่นยำสูงสุด', {
            'intent': 'discovery', 'criterion': 'ใช้กล้อง BASLER และมีความแม่นยำสูงสุด'})
        self.assertEqual((r.criterion, r.rank_by), ('ใช้กล้อง BASLER', 'accuracy'))
        # No superlative in the user's words, or nothing Python can read: no ranking.
        r = self.classify('Which projects use BASLER?', {'intent': 'discovery', 'criterion': 'BASLER', 'rank_by': 'accuracy'})
        self.assertEqual((r.criterion, r.rank_by), ('BASLER', ''))
        r = self.classify('Which project has the best camera?', {'intent': 'discovery', 'criterion': 'best camera'})
        self.assertEqual((r.criterion, r.rank_by), ('best camera', ''))

    def test_ranking_needs_the_quantity_and_keeps_the_condition(self):
        # qwen3:14b 2026-11-11: rank_by filled and the order also left in the condition.
        r = self.classify('Which project has the highest accuracy brass rod project or tray checker project ?', {
            'intent': 'discovery', 'criterion': 'highest accuracy', 'rank_by': 'accuracy',
            'project_names': ['brass rod', 'tray checker'], 'required_terms': ['brass rod']})
        self.assertEqual((r.criterion, r.rank_by), ('', 'accuracy'))
        # The condition only in required_terms: rank the projects that have it.
        r = self.classify('Which project using BASLER CAMERA and has the Highest accuracy ?', {
            'intent': 'discovery', 'criterion': 'has the Highest accuracy', 'rank_by': 'accuracy',
            'required_terms': ['BASLER CAMERA']})
        self.assertEqual((r.criterion, r.rank_by), ('BASLER CAMERA', 'accuracy'))
        # The ranked quantity is never the condition (H17: required_terms ["accuracy"]).
        r = self.classify('Which project has the highest accuracy brass rod project or tray checker project ?', {
            'intent': 'discovery', 'criterion': 'highest accuracy', 'rank_by': 'accuracy',
            'required_terms': ['accuracy', 'highest accuracy']})
        self.assertEqual((r.criterion, r.rank_by), ('', 'accuracy'))
        # "most similar" names no quantity: not a ranking by accuracy.
        r = self.classify('A customer wants to inspect labels on bottles. Which of our past projects is the most '
                          'similar, and why?', {'intent': 'discovery', 'criterion': 'inspect labels on bottles',
                                                'rank_by': 'accuracy'})
        self.assertEqual((r.criterion, r.rank_by), ('inspect labels on bottles', ''))
        # A superlative that names its quantity still ranks.
        r = self.classify('Which project is the fastest?', {'intent': 'discovery', 'rank_by': 'cycle time'})
        self.assertEqual(r.rank_by, 'cycle time')

    def test_a_named_project_without_which_is_not_discovery(self):
        meslinker = 'Concept Design - BlueLeaf Engineering - DataBridge'
        r = self.classify('ปัญหาของลูกค้าในโปรเจค Data Bridge มีอะไรบ้าง', {
            'intent': 'discovery', 'criterion': 'ปัญหาของลูกค้า', 'project_names': [meslinker]})
        self.assertEqual((r.intent, r.project_names), ('scoped_question', [meslinker]))
        for question in ['กล้อง BASLER ใช้ใน project ไหนบ้าง', 'Which projects use a PLC?', 'What projects use Cognex?']:
            r = self.classify(question, {'intent': 'discovery', 'criterion': 'x', 'project_names': ['brass rod']})
            self.assertEqual(r.intent, 'discovery', question)
        # "Which project(s)" asks for projects even when labelled scoped (qwen3:14b, D3); a bare
        # "which" about a named project stays scoped.
        r = self.classify('โปรเจคไหนใช้ deep learning บ้าง', {'intent': 'scoped_question'})
        self.assertEqual(r.intent, 'discovery')
        r = self.classify('Which camera does the ACME project use?', {'intent': 'scoped_question'})
        self.assertEqual(r.intent, 'scoped_question')

    def test_a_reply_that_breaks_the_schema_is_asked_once_more(self):
        # qwen3:14b S16 2026-11-11: one invalid reply failed the whole question.
        from ragsale.rag.answering import GenerationError
        def reply(content):
            return io.BytesIO(json.dumps({'message': {'content': content}}).encode())
        good = json.dumps({'intent': 'scoped_question'})
        with patch('urllib.request.urlopen', side_effect=[reply('{"intent": "nonsense"}'), reply(good)]) as call:
            self.assertEqual(classify_question('tell me about Hitachi UX', [], 60).intent, 'scoped_question')
        self.assertEqual(call.call_count, 2)
        with patch('urllib.request.urlopen', side_effect=[reply('{'), reply('{')]) as call:
            with self.assertRaises(GenerationError):
                classify_question('tell me about Hitachi UX', [], 60)
        self.assertEqual(call.call_count, 2)  # Only once more.

    def test_classification_payload_and_empty_criterion_fallback(self):
        body = {'message': {'content': json.dumps({'intent': 'discovery', 'criterion': '', 'search_query': 'PLC'})}}
        with patch('urllib.request.urlopen', return_value=io.BytesIO(json.dumps(body).encode())) as call:
            intent = classify_question('Which projects use a PLC?', ['Valve'], 30)
        self.assertEqual(intent.criterion, 'Which projects use a PLC?')
        payload = json.loads(call.call_args.args[0].data)
        self.assertEqual(payload['format']['properties']['intent']['enum'],
                         ['discovery', 'scoped_question', 'comparison', 'ambiguous_question', 'report'])
        self.assertIn('Valve', payload['messages'][1]['content'])
        self.assertIn('Asking a value is NOT discovery', payload['messages'][0]['content'])


if __name__ == '__main__':
    unittest.main()


class ListQuestionTests(unittest.TestCase):
    """👎 2026-11-26: "โปรเจคที่ใช้ deep learning" (no ไหน) was answered from the Open eVision manuals whose
    file names say "Deep Learning"; "projects that …" asks for a list as "which projects" does."""

    def test_projects_that_asks_for_a_list(self):
        from ragsale.rag.agent_discovery import _asks_which, _asks_which_projects
        for question in ['โปรเจคที่ใช้ deep learning', 'โปรเจ็คที่ใช้ PLC', 'มีโครงการที่ตรวจ barcode ไหม',
                         'Projects that use deep learning?', 'projects using a PLC', 'list all projects with a ring light',
                         'โปรเจคไหนใช้ deep learning บ้าง', 'Which projects use a PLC?']:
            self.assertTrue(_asks_which_projects(question), question)
            self.assertTrue(_asks_which(question), question)

    def test_a_named_or_numbered_project_is_not_a_list(self):
        from ragsale.rag.agent_discovery import _asks_which_projects
        for question in ['ขอรายละเอียดโปรเจคที่ชื่อ ORION', 'แล้วโปรเจคที่แล้วล่ะ', 'โปรเจคที่ 2 ราคาเท่าไหร่',
                         'ปัญหาของลูกค้าในโปรเจค Data Bridge มีอะไรบ้าง', 'Which camera does ACME use?',
                         'การเชื่อมต่อทั้งหมดของเครื่องปริ้น ink jet hitachi', 'tell me about Hitachi UX']:
            self.assertFalse(_asks_which_projects(question), question)
