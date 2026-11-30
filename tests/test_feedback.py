import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from ragsale import feedback
from ragsale.api.main import app

SOURCES = [{'filename': 'Bolt Inspection Report.pdf', 'page': 3, 'project_name': 'Bolt Inspection Report', 'citation': 1}]



def as_admin(test):
    """The admin login (api/admin.py) for a test that calls admin routes."""
    from ragsale.api.admin import require_admin
    app.dependency_overrides[require_admin] = lambda: None
    test.addCleanup(app.dependency_overrides.pop, require_admin, None)

class FeedbackTests(unittest.IsolatedAsyncioTestCase):
    """👍/👎 from the chat, stored with the question, answer and sources (temporary database)."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        patcher = patch.object(feedback, 'FEEDBACK_DB', Path(self.tmp.name) / 'feedback.sqlite3')
        patcher.start()
        self.addCleanup(patcher.stop)
        as_admin(self)

    async def call(self, method, url, **kwargs):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
            return await client.request(method, url, **kwargs)

    async def test_a_down_vote_with_a_comment_is_kept_with_its_question_and_sources(self):
        posted = await self.call('POST', '/api/feedback', json={
            'rating': 'down', 'question': 'What equipment did Bolt Inspection project use?',
            'answer': '- Tower Light [1]', 'sources': SOURCES, 'intent': 'scoped_question', 'seconds': 8.2})
        self.assertEqual(posted.status_code, 201)
        feedback_id = posted.json()['feedback_id']
        self.assertEqual((await self.call('PUT', f'/api/feedback/{feedback_id}/comment',
                                          json={'comment': 'IV2-G30F is missing'})).status_code, 200)
        row = (await self.call('GET', '/api/feedback')).json()[0]
        self.assertEqual((row['rating'], row['comment'], row['intent'], row['sources'][0]['page']),
                         ('down', 'IV2-G30F is missing', 'scoped_question', 3))

    async def test_bad_requests_are_refused(self):
        bad = await self.call('POST', '/api/feedback', json={'rating': 'meh', 'question': 'Q', 'answer': 'A'})
        self.assertEqual(bad.status_code, 422)
        missing = await self.call('PUT', '/api/feedback/999/comment', json={'comment': 'x'})
        self.assertEqual(missing.status_code, 404)

    def test_export_csv_and_json(self):
        feedback.save_feedback('up', 'ราคาเท่าไหร่', '560,000 บาท [1]', SOURCES)
        feedback.save_feedback('down', 'Q2', 'A2', comment='wrong project')
        out = Path(self.tmp.name)
        feedback.main(['--export', str(out / 'f.csv')])
        feedback.main(['--export', str(out / 'f.json')])
        rows = list(csv.reader((out / 'f.csv').open(encoding='utf-8-sig')))
        self.assertEqual((rows[1][1], rows[1][3], rows[1][5]), ('up', 'ราคาเท่าไหร่', 'Bolt Inspection Report.pdf p3'))
        self.assertEqual([r['rating'] for r in json.loads((out / 'f.json').read_text())], ['down', 'up'])
