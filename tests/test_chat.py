import unittest
from unittest.mock import AsyncMock, patch
import httpx
from ragsale.api.main import app
from ragsale.rag.answering import GenerationError


class ChatTests(unittest.IsolatedAsyncioTestCase):
    async def test_response_and_failure(self):
        result={'answer':'Not enough information.','sources':[],'insufficient_evidence':True}
        with patch('ragsale.api.chat.run_in_threadpool', new=AsyncMock(return_value=result)) as worker:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),base_url='http://test') as client:
                r=await client.post('/api/chat',json={'question':'What happened?'})
                self.assertEqual(r.status_code,200)
                self.assertEqual(r.json()['answer'], result['answer'])
                self.assertEqual(r.json()['type'], 'answer')
                self.assertEqual(r.json()['project_options'], [])
                self.assertGreaterEqual(r.json()['timings']['total_seconds'], 0)
                self.assertEqual((await client.post('/api/chat',json={'question':' '})).status_code,422)
                worker.side_effect=GenerationError('Ollama unavailable')
                failure = await client.post('/api/chat',json={'question':'What?'})
                self.assertEqual(failure.status_code,503)
                self.assertEqual(failure.json()['detail']['message'], 'Ollama unavailable')
                self.assertIn('timings', failure.json()['detail'])


class SlowAnswerTests(unittest.IsolatedAsyncioTestCase):
    """A "which projects" question over hundreds of projects can take minutes: spaces keep the browser
    waiting (Firefox gives up after 5 minutes without a byte), then the JSON follows."""

    async def asked(self, worker):
        import asyncio
        import json
        with patch('ragsale.api.chat.KEEP_ALIVE_AFTER', 0.05), patch('ragsale.api.chat.KEEP_ALIVE_EVERY', 0.02), \
             patch('ragsale.api.chat.run_in_threadpool', new=worker):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
                response = await client.post('/api/chat', json={'question': 'Which projects use a PLC?'})
        return response, json.loads(response.text)

    async def test_a_slow_answer_streams_spaces_then_the_answer(self):
        import asyncio

        async def slow(*args):
            await asyncio.sleep(0.2)
            return {'answer': 'Projects with supporting excerpts: uses a PLC', 'sources': [], 'insufficient_evidence': False}
        response, body = await self.asked(slow)
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.text.startswith(' '))
        self.assertEqual(body['answer'], 'Projects with supporting excerpts: uses a PLC')
        self.assertGreaterEqual(body['timings']['total_seconds'], 0.2)

    async def test_a_slow_failure_says_so_in_the_body(self):
        import asyncio

        async def slow(*args):
            await asyncio.sleep(0.2)
            raise GenerationError('Ollama unavailable')
        response, body = await self.asked(slow)
        self.assertEqual((response.status_code, body['status'], body['detail']['message']),
                         (200, 503, 'Ollama unavailable'))
