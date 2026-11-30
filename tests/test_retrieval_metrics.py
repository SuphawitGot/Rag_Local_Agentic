import unittest

from evaluation import retrieval_eval
from evaluation import retrieval_metrics as rm


def excerpts(*pages):
    return [{'page': page} for page in pages]


class RetrievalMetricTests(unittest.TestCase):
    def test_ranks_count_excerpts_in_each_projects_own_list(self):
        case = {'id': 'S', 'kind': 'scoped', 'projects': ['A'], 'evidence': [['A', 4], ['A', 5]]}
        lists = {'A': excerpts(9, 9, 4, 7, 2, 8, 5)}
        row = rm.case_metrics(case, lists)
        self.assertEqual(row['ranks'], {'A#4': 3, 'A#5': 7})
        self.assertEqual((row['agent_k'], row['first_rank'], row['reciprocal_rank']), (5, 3, .333))
        self.assertEqual(row['hit'], {'1': False, '3': True, '5': True, '10': True})
        self.assertEqual(row['recall'], {'1': 0.0, '3': .5, '5': .5, '10': 1.0})
        self.assertEqual(row['seen_by_agent'], 1)  # p5 is 7th: past the 5 excerpts the agent reads.

    def test_a_page_missing_from_the_list_has_no_rank(self):
        case = {'id': 'S', 'kind': 'scoped', 'projects': ['A'], 'evidence': [['A', 3]]}
        row = rm.case_metrics(case, {'A': excerpts(14, 28, 32)})
        self.assertEqual((row['ranks'], row['first_rank'], row['reciprocal_rank']), ({'A#3': None}, None, 0.0))
        self.assertFalse(row['hit']['10'])

    def test_which_projects_cases_count_expected_projects_seen_in_three_excerpts(self):
        # D6 2026-11-16: Preform's page was the 6th excerpt, so the agent never read it.
        case = {'id': 'D6', 'kind': 'discovery', 'expected_projects': ['Nexo', 'Preform', 'Spool'],
                'evidence': [['Nexo', 14], ['Preform', 4], ['Spool', 4]]}
        lists = {'Nexo': excerpts(14), 'Preform': excerpts(1, 2, 3, 5, 6, 4), 'Spool': excerpts(3, 4)}
        row = rm.case_metrics(case, lists)
        self.assertEqual(row['agent_k'], 3)
        self.assertEqual(row['projects'], {'Nexo': 1, 'Preform': 6, 'Spool': 2})
        self.assertEqual(row['projects_seen'], 2)
        summary = rm.summarize([row])
        self.assertEqual(summary['discovery_projects_seen'], [2, 3])
        self.assertEqual(summary['pages_seen_by_agent'], [2, 3])

    def test_top_page_ids_are_distinct_pages_of_projects_with_evidence(self):
        case = {'id': 'C', 'kind': 'comparison', 'projects': ['A', 'B'], 'evidence': [['A', 4], ['B', 13]]}
        lists = {'A': excerpts(4, 4, 9), 'B': excerpts(13, 2), 'C': excerpts(1)}
        self.assertEqual(rm.top_page_ids(case, lists, 2), ['A#4', 'B#13', 'B#2'])
        self.assertEqual(rm.agent_k(case), 3)

    def test_the_agents_own_search_scope_and_query(self):
        projects = [{'project_name': 'Tray Checker', 'kind': 'project', 'documents': [{'filename': 'Tray Checker.pdf'}]},
                    {'project_name': 'Hitachi manual', 'kind': 'reference', 'documents': [{'filename': 'Hitachi manual.pdf'}]},
                    {'project_name': 'brass rod', 'kind': 'project', 'documents': [{'filename': 'brass rod.pdf'}]}]
        discovery = {'id': 'D', 'kind': 'discovery', 'question': 'Which projects use BASLER?',
                     'expected_projects': ['brass rod'], 'evidence': [['brass rod', 16]]}
        self.assertEqual([p['project_name'] for p in retrieval_eval.scope_for(discovery, projects)],
                         ['Tray Checker', 'brass rod'])  # Manuals are left out, as in the agent.
        scoped = {'id': 'S', 'kind': 'scoped', 'question': 'What is the price of the Tray Checker system?',
                  'projects': ['Tray Checker'], 'evidence': [['Tray Checker', 13]]}
        scope = retrieval_eval.scope_for(scoped, projects)
        self.assertEqual([p['project_name'] for p in scope], ['Tray Checker'])
        # The agent removes the project's own name from a one-project search.
        self.assertNotIn('Tray', retrieval_eval.query_for(scoped, scope))


if __name__ == '__main__':
    unittest.main()
