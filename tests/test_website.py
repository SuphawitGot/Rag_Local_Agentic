import unittest

from unittest.mock import patch

import httpx

from ragsale.api.main import WEBSITE, app


@unittest.skipUnless((WEBSITE / 'index.html').is_file(), 'frontend/dist is not built')
class WebsiteTests(unittest.IsolatedAsyncioTestCase):
    """One process serves the built website and the API (the one-click start)."""

    async def test_website_and_api_share_one_port(self):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://test') as client:
            page = await client.get('/')
            self.assertEqual(page.status_code, 200)
            self.assertIn('<div id="root">', page.text)
            self.assertEqual(page.headers['cache-control'], 'no-cache')  # A new release shows at once.
            with patch('ragsale.api.health.cached_warnings', return_value=[]):
                health = (await client.get('/api/health')).json()
            self.assertEqual(health, {'status': 'ok', 'warnings': []})  # /api still wins.
