import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from ragsale import backup, deploy_check

RELEASED = {'/api/version': {'version': deploy_check.RELEASED_OLLAMA},
            '/api/tags': {'models': [{'name': 'ragsale-qwen3-14b:latest', 'digest': deploy_check.RELEASED_QWEN_DIGEST}]}}


class DeployCheckTests(unittest.TestCase):
    """Nobody looks after the RagSale PC: what changed under it must show on the website."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.backups = Path(self.tmp.name)
        patch.object(backup, 'BACKUP_DIR', self.backups).start()
        patch.object(deploy_check, 'free_gb', return_value=100.0).start()
        patch.dict(os.environ, {'QWEN_MODEL': 'ragsale-qwen3-14b'}).start()
        self.addCleanup(patch.stopall)
        self.ollama = dict(RELEASED)
        patch.object(deploy_check, '_ollama', side_effect=lambda path, timeout=2: self.ollama[path]).start()
        (self.backups / f'{backup.PREFIX}20261126-123000.tar.gz').write_bytes(b'x')

    def codes(self):
        return [w['code'] for w in deploy_check.check()]

    def test_as_released_there_is_no_warning(self):
        self.assertEqual(deploy_check.check(), [])

    def test_a_changed_ollama_or_qwen_file_is_shown(self):
        self.ollama['/api/version'] = {'version': '0.41.0'}
        self.ollama['/api/tags'] = {'models': [{'name': 'ragsale-qwen3-14b:latest', 'digest': 'f' * 64}]}
        self.assertEqual(self.codes(), ['ollama_changed', 'qwen_changed'])

    def test_a_missing_qwen_and_a_stopped_ollama_are_shown(self):
        self.ollama['/api/tags'] = {'models': [{'name': 'qwen3:14b', 'digest': deploy_check.RELEASED_QWEN_DIGEST}]}
        self.assertEqual(self.codes(), ['qwen_missing'])
        with patch.object(deploy_check, '_ollama', side_effect=OSError('refused')):
            self.assertEqual(self.codes(), ['ollama_down'])

    def test_a_full_disk_and_old_backups_are_shown(self):
        old = time.time() - 5 * 86400
        for archive in self.backups.iterdir():
            os.utime(archive, (old, old))
        with patch.object(deploy_check, 'free_gb', return_value=3.0):
            warnings = deploy_check.check()
        self.assertEqual([w['code'] for w in warnings], ['disk_full', 'backup_old'])
        self.assertIn('5 days old', warnings[1]['message'])
        for archive in self.backups.iterdir():
            archive.unlink()
        self.assertEqual(self.codes(), ['backup_old'])  # No backup at all.

    def test_a_broken_check_does_not_break_the_health_route(self):
        patch.dict(deploy_check._cache, {'at': 0.0, 'warnings': []}).start()
        with patch.object(deploy_check, 'check', side_effect=RuntimeError('boom')):
            self.assertEqual([w['code'] for w in deploy_check.cached_warnings()], ['check_failed'])


if __name__ == '__main__':
    unittest.main()
