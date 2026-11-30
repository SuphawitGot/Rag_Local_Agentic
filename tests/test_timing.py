import asyncio
import unittest
from unittest.mock import patch

from ragsale.rag.timing import capture, stage


class TimingTests(unittest.TestCase):
    def test_nested_stages_do_not_double_count(self):
        with patch('ragsale.rag.timing.perf_counter', side_effect=[0, 1, 2, 3, 5, 7]):
            with capture() as timer:
                with stage('search'):
                    with stage('embedding'): pass
                result = timer.result()
        rows = {r['name']: r for r in result['stages']}
        self.assertEqual(rows['search']['seconds'], 3)
        self.assertEqual(rows['embedding']['seconds'], 1)
        self.assertEqual(result['total_seconds'], 7)
        self.assertEqual(result['other_seconds'], 3)

    def test_failure_recorded_and_capture_restored(self):
        with capture() as timer:
            with self.assertRaises(ValueError):
                with stage('model'): raise ValueError('failure')
            with stage('model'): pass
            self.assertEqual(timer.result()['stages'][0]['calls'], 2)
        with capture() as next_timer:
            self.assertEqual(next_timer.result()['stages'], [])


class IsolationTests(unittest.IsolatedAsyncioTestCase):
    async def test_concurrent_requests_and_thread_context(self):
        def work(name):
            with stage(name): pass
        async def request(name):
            with capture() as timer:
                await asyncio.to_thread(work, name)
                return timer.result()
        results = await asyncio.gather(request('first'), request('second'))
        self.assertEqual([r['name'] for r in results[0]['stages']], ['first'])
        self.assertEqual([r['name'] for r in results[1]['stages']], ['second'])
