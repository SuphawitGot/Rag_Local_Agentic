import unittest

from ragsale.rag.exact_search import _pattern, find_text

PROJECTS = [{'project_id': 'bolt', 'project_name': 'Bolt Inspection',
             'documents': [{'document_id': 'd1', 'filename': 'Bolt.pdf'}]},
            {'project_id': 'acme', 'project_name': 'ACME', 'documents': [{'document_id': 'd2', 'filename': 'ACME.pdf'}]}]


class FakeCollection:
    """ChromaDB's get(): every stored chunk of the asked documents."""
    rows = [('c2', 'Hardware Setup\nIV2-G500MA + OP-10001\nIV2-G30F', {'document_id': 'd1', 'filename': 'Bolt.pdf', 'page': 3, 'chunk_index': 1}),
            ('c1', 'Concept: iv2 g30f amplifier', {'document_id': 'd1', 'filename': 'Bolt.pdf', 'page': 1, 'chunk_index': 0}),
            ('c3', 'TACME! logo, ตรวจสอบสิ่งแปลกปลอมบนชิ้นงาน', {'document_id': 'd2', 'filename': 'ACME.pdf', 'page': 2, 'chunk_index': 0})]

    def get(self, where, include):
        wanted = set(where['document_id']['$in'])
        rows = [r for r in self.rows if r[2]['document_id'] in wanted]
        return {'ids': [r[0] for r in rows], 'documents': [r[1] for r in rows], 'metadatas': [r[2] for r in rows]}


class ExactSearchTests(unittest.TestCase):
    def test_codes_match_with_any_separator_and_only_as_whole_words(self):
        self.assertTrue(_pattern('IV2-G30F').search('use the iv2 g30f amplifier'))
        self.assertTrue(_pattern('IV2-G30F').search('IV2G30F'))
        self.assertFalse(_pattern('ACME').search('TACME!'))           # OCR noise glued to a word.
        self.assertTrue(_pattern('สิ่งแปลกปลอม').search('ตรวจสอบสิ่งแปลกปลอมบนชิ้นงาน'))  # Thai: contained.
        self.assertIsNone(_pattern('A1'))                                # Too short to look up.

    def test_find_text_returns_each_projects_pages_in_order(self):
        found = find_text('IV2-G30F', PROJECTS, collection=FakeCollection())
        self.assertEqual(list(found), ['bolt'])
        self.assertEqual([e['page'] for e in found['bolt']['evidence']], [1, 3])
        self.assertEqual(found['bolt']['evidence'][1]['chunk_id'], 'c2')
        self.assertEqual(find_text('ACME', PROJECTS, collection=FakeCollection()), {})
