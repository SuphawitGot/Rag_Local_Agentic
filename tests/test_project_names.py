import unittest
from unittest.mock import patch

from ragsale.rag.project_names import distinctive_name_projects, named_projects, only_names, shared_name
from ragsale.rag.project_chat import project_chat


def project(identity, name):
    return {'project_id': identity, 'project_name': name,
            'documents': [{'document_id': identity, 'filename': name + '.pdf'}]}


BRASS = project('brass', 'brass rod')
VALVE = project('valve', 'QVX_Valve Inspection')


class ProjectNameTests(unittest.TestCase):
    def test_mixed_thai_name_can_omit_generic_report_word(self):
        medicine = project('medicine', 'Test Report ยา')
        self.assertEqual(named_projects('test ยา ใช้ software หรือ technology อะไรบ้าง', [medicine, VALVE]), [medicine])
        self.assertEqual(named_projects('test ยาง ใช้ software อะไร', [medicine, VALVE]), [])

    def test_shortened_valve_name_routes_directly(self):
        question = 'Summary valve inspection'
        self.assertEqual(named_projects(question, [BRASS, VALVE]), [VALVE])
        with patch('ragsale.rag.project_chat.list_projects', return_value=[BRASS, VALVE]), patch(
            'ragsale.rag.project_chat.answer_in_projects', return_value={'type': 'answer'}
        ) as answer, patch('ragsale.rag.project_chat.assess_projects') as assess:
            self.assertEqual(project_chat(question)['type'], 'answer')
            answer.assert_called_once_with(question, 3, [VALVE])
            assess.assert_not_called()

    def test_shared_shortened_name_still_asks_and_full_name_wins(self):
        other = project('other', 'ABC Valve Inspection')
        self.assertEqual(named_projects('Summary valve inspection', [VALVE, other]), [VALVE, other])
        self.assertEqual(named_projects('Summary QVX Valve Inspection', [VALVE, other]), [VALVE])
        with patch('ragsale.rag.project_chat.list_projects', return_value=[BRASS, VALVE, other]):
            result = project_chat('Summary valve inspection')
            self.assertEqual(result['type'], 'clarification')
            self.assertEqual([p['project_id'] for p in result['project_options']], ['valve', 'other'])

    def test_generic_shortened_phrase_does_not_select_a_project(self):
        self.assertEqual(named_projects('Summarize inspection report', [project('x', 'QVX Inspection Report')]), [])
        self.assertEqual(named_projects('Summary valve', [VALVE]), [])

    def test_exact_question_and_normalized_names(self):
        for question in ['Can you summarize Scope of Work of brass rod test ?',
                         'Summarize BRASS-ROD.pdf', 'Summarize brass_rod test.',
                         'Summarize brass   rod']:
            self.assertEqual(named_projects(question, [BRASS, VALVE]), [BRASS])

    def test_partial_shared_words_do_not_establish_scope(self):
        for question in ['What is the rod accuracy?', 'What is Camera A accuracy?',
                         'Summarize brass pipeline', 'What are inspection results?']:
            self.assertEqual(named_projects(question, [BRASS, VALVE]), [])
        self.assertEqual(named_projects('Summarize the report', [project('generic', 'report')]), [])

    def test_comparison_and_exclusion_do_not_narrow_to_one_project(self):
        for question in ['Compare brass rod with another project',
                         'All projects except brass rod', 'Not brass rod',
                         'Compare brass rod versus QVX Valve Inspection']:
            self.assertEqual(named_projects(question, [BRASS, VALVE]), [])

    def test_filename_alias_and_duplicate_names(self):
        renamed = {**BRASS, 'project_name': 'Customer project 1'}
        self.assertEqual(named_projects('Summarize brass rod', [renamed]), [renamed])
        duplicate = project('brass2', 'brass rod')
        self.assertEqual(named_projects('Summarize brass rod', [BRASS, duplicate]), [BRASS, duplicate])

    def test_named_route_bypasses_scope_model_even_with_200_projects(self):
        projects = [BRASS] + [project(str(i), f'Unrelated project {i}') for i in range(199)]
        question = 'Can you summarize Scope of Work of brass rod test ?'
        with patch('ragsale.rag.project_chat.list_projects', return_value=projects), patch(
            'ragsale.rag.project_chat.answer_in_projects', return_value={'type': 'answer', 'answer': 'Summary'}
        ) as answer, patch('ragsale.rag.project_chat.assess_projects') as assess, patch(
            'ragsale.rag.project_chat.retrieve_projects'
        ) as candidates:
            self.assertEqual(project_chat(question)['type'], 'answer')
            answer.assert_called_once_with(question, 3, [BRASS])
            assess.assert_not_called()
            candidates.assert_not_called()

    def test_duplicate_name_asks_only_matching_projects(self):
        duplicate = project('brass2', 'brass rod')
        with patch('ragsale.rag.project_chat.list_projects', return_value=[BRASS, VALVE, duplicate]), patch(
            'ragsale.rag.project_chat.answer_in_projects'
        ) as answer:
            result = project_chat('Summarize brass rod')
            self.assertEqual(result['type'], 'clarification')
            self.assertEqual([p['project_id'] for p in result['project_options']], ['brass', 'brass2'])
            answer.assert_not_called()


def covered(identity, name, cover):
    return {'project_id': identity, 'project_name': name,
            'documents': [{'document_id': identity, 'filename': name + '.pdf', 'cover_title': cover}]}


# Cover titles read from the indexed PDFs (2026-10-15).
COVERS = [covered('deltaco', 'Concept Design- PQR-Deltaco check measure scope',
                  'Collect data from temperature controller and logging'),
          covered('brass', 'brass rod', 'Vision System check Brass Rod'),
          covered('flange', 'Test Report Flange', 'Vision System check Flange'),
          covered('tray', 'Tray Checker', 'Vision System Tray check'),
          covered('cocopure', 'Cocopure_Riverside rev1', 'Bottle label completeness Inspection')]


class CoverNameTests(unittest.TestCase):
    def test_words_on_several_covers_are_dropped_and_short_names_unused(self):
        from ragsale.rag.project_names import cover_aliases
        aliases = cover_aliases(COVERS)
        self.assertEqual(aliases['deltaco'], ['collect data from temperature controller and logging'])
        self.assertEqual(aliases['brass'], ['brass rod'])         # "vision system check" is on 3 covers.
        self.assertEqual(aliases['flange'], [])                      # Only "flange" left: one word.
        self.assertEqual(aliases['cocopure'], ['bottle label completeness inspection'])  # Under 3 here.

    def test_cover_name_finds_a_project_only_when_asked_to(self):
        question = 'What is the cycle time of the temperature controller logging project?'
        self.assertEqual([p['project_id'] for p in named_projects(question, COVERS)], ['deltaco'])
        self.assertEqual(named_projects(question, COVERS, covers=False), [])
        self.assertEqual(named_projects('What vision system does it use?', COVERS), [])

    def test_resolve_by_cover_name(self):
        from ragsale.rag.agent_reports import resolve_projects
        found, similar = resolve_projects(['temperature controller logging'], COVERS)
        self.assertEqual(([p['project_id'] for p in found], similar), (['deltaco'], []))
        self.assertEqual(resolve_projects(['vision system'], COVERS), ([], []))
        self.assertEqual(resolve_projects(['temperature controller logging'], COVERS, covers=False), ([], []))


class CapitalNameTests(unittest.TestCase):
    """One capitalised name word may name a project (2026-10-21: "ขอรายละเอียด ORION หน่อย")."""

    PROJECTS = [{'project_id': f'p{i}', 'project_name': name, 'documents': [{'document_id': f'd{i}', 'filename': name + '.pdf'}]}
                for i, name in enumerate(['ORION ELECTRIC - Welding machine monitoring', 'brass rod',
                                          'Brass Clad Roll test report', 'QVX_Valve Inspection',
                                          'Smart Camera for counting pen', 'ACME AUTO LABEL INSPECTION-REVISE1'])]

    def names(self, question, single_word=True):
        return [p['project_name'] for p in named_projects(question, self.PROJECTS, single_word=single_word)]

    def test_a_unique_capitalised_word_names_its_project(self):
        self.assertEqual(self.names('ขอรายละเอียด ORION หน่อย'), ['ORION ELECTRIC - Welding machine monitoring'])
        self.assertEqual(self.names('orion details'), ['ORION ELECTRIC - Welding machine monitoring'])
        self.assertEqual(self.names('ACME cycle time'), ['ACME AUTO LABEL INSPECTION-REVISE1'])

    def test_ordinary_shared_short_or_generic_words_name_nothing(self):
        self.assertEqual(self.names('What camera is used?'), [])     # "Camera" is not written in capitals.
        self.assertEqual(self.names('brass details'), [])           # Two projects, not capitals.
        self.assertEqual(self.names('QVX robot details'), [])        # 3 letters: the company's own name.
        self.assertEqual(self.names('inspection details'), [])       # Generic.
        self.assertEqual(self.names('ORION and ACME'), [])         # Two projects: not one.
        self.assertEqual(self.names('ORION details', single_word=False), [])  # "Which projects" questions.


HITACHI = [project('h1', 'Hitachi_UX_Instruction_Manual'), project('h2', 'Hitachi_UX_Technical_Manual'),
           project('h3', 'Hitachi_UX_Series_Brochure_and_Datasheet')]
PAGES = {'h1': 'Hitachi UX ink jet printer manual', 'h2': 'RS-232C communication of the Hitachi UX',
         'h3': 'Hitachi UX datasheet', 'brass': 'camera check of brass rod',
         'valve': 'camera check of valve'}


def mentioned_in(word, projects, pages=PAGES):
    return [p for p in projects if word in pages.get(p['project_id'], '').lower()]


class DistinctiveNameTests(unittest.TestCase):
    CATALOG = HITACHI + [BRASS, VALVE]

    def test_one_name_word_no_other_project_mentions_names_its_files(self):
        for question in ('hitachi', 'การเชื่อมต่อทั้งหมดของเครื่องปริ้น ink jet hitachi', 'Hitachi print speed?'):
            self.assertEqual(distinctive_name_projects(question, self.CATALOG, mentioned_in), HITACHI, question)
        self.assertEqual(distinctive_name_projects('brass price?', self.CATALOG, mentioned_in), [BRASS])

    def test_a_word_other_pages_use_or_a_document_kind_names_nothing(self):
        for question in ('what camera is used?', 'check the manual', 'show the datasheet',
                         'compare hitachi and brass', 'hitachi except the brochure'):
            self.assertEqual(distinctive_name_projects(question, self.CATALOG, mentioned_in), [], question)
        pages = {**PAGES, 'brass': 'printed with a Hitachi ink jet'}
        self.assertEqual(distinctive_name_projects(
            'hitachi', self.CATALOG, lambda w, ps: mentioned_in(w, ps, pages)), [])

    def test_more_files_than_a_comparison_takes_name_nothing(self):
        many = [project(f'h{i}', f'Hitachi_File_{i}') for i in range(7)]
        self.assertEqual(distinctive_name_projects('hitachi', many, lambda w, ps: []), [])


class LooksBeyondTests(unittest.TestCase):
    def test_all_means_beyond_only_with_projects_or_files(self):
        from ragsale.rag.agent_controller import _looks_beyond
        for question in ('all projects that use a PLC', 'โครงการทั้งหมดที่ใช้ PLC', 'compare hitachi with others',
                         'ทุกโปรเจคที่ใช้กล้อง', 'any project other than ACME'):
            self.assertTrue(_looks_beyond(question), question)
        for question in ('การเชื่อมต่อทั้งหมดของเครื่องปริ้น ink jet hitachi', 'all connections of the Hitachi UX',
                         'what is the price of ACME'):
            self.assertFalse(_looks_beyond(question), question)


class BareNameTests(unittest.TestCase):
    def test_only_names_and_filler_words_ask_nothing(self):
        for question in ('hitachi', 'Hitachi UX', 'HITACHI UX manual', 'โปรเจค hitachi'):
            self.assertTrue(only_names(question, HITACHI), question)
        for question in ('hitachi print speed', 'tell me about Hitachi UX', 'hitachi report', 'สรุป hitachi', 'hitachi ราคาเท่าไหร่', '?', 'brass'):
            self.assertFalse(only_names(question, HITACHI), question)

    def test_the_files_are_called_by_their_shared_leading_words(self):
        self.assertEqual(shared_name(HITACHI, 'hitachi'), 'Hitachi UX')
        self.assertEqual(shared_name([BRASS], 'x'), 'brass rod')
        self.assertEqual(shared_name([BRASS, VALVE], 'rods'), 'rods')


class NameOrTopicTests(unittest.TestCase):
    """👎 #27, 2026-11-26: "deep learning" is in five file names but on the pages of ten other projects, so it
    is a topic. Taken as a name, "โปรเจคที่ใช้ deep learning" was answered from the Open eVision manuals."""

    def setUp(self):
        def doc(name):
            return {'project_id': f'p-{name}', 'project_name': name,
                    'documents': [{'document_id': f'd-{name}', 'filename': f'{name}.pdf'}]}
        self.projects = [doc('D136ET-Using_Deep_Learning_Inspection_Tools'), doc('open eVision Deep Learning parameter'),
                         doc('Hitachi_UX_Technical_Manual'), doc('brass rod'), doc('Test Report ยา'), doc('Cake')]
        pages = {'deep learning': {'p-brass rod', 'p-Test Report ยา', 'p-Cake'}, 'hitachi ux': set()}
        self.mentioned_in = lambda phrase, projects: {p['project_id']: {} for p in projects
                                                      if p['project_id'] in pages.get(phrase, set())}

    def names(self, question):
        from ragsale.rag.project_names import named_projects
        return [p['project_name'] for p in named_projects(question, self.projects, single_word=True,
                                                          mentioned_in=self.mentioned_in)]

    def test_a_phrase_many_other_projects_write_is_a_topic(self):
        self.assertEqual(self.names('โปรเจคที่ใช้ deep learning'), [])
        self.assertEqual(self.names('deep learning มีงานไหม'), [])

    def test_a_phrase_no_other_project_writes_is_still_a_name(self):
        self.assertEqual(self.names('tell me about Hitachi UX'), ['Hitachi_UX_Technical_Manual'])

    def test_a_full_name_is_always_a_name(self):
        self.assertEqual(self.names('What is the price in Test Report ยา?'), ['Test Report ยา'])

    def test_without_the_page_lookup_nothing_changes(self):
        from ragsale.rag.project_names import named_projects
        self.assertEqual(len(named_projects('โปรเจคที่ใช้ deep learning', self.projects, single_word=True)), 2)
