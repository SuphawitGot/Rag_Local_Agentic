"""Checks that what RagSale was released and measured with is still what it runs with.

RagSale runs on one PC with nobody looking after it (2026-11-26). Its answers depend on things outside
the code that can change silently: an Ollama update (0.24 -> 0.40 made Qwen 2x slower and changed the
evaluation 81 -> 77 with the same code), a newer download of the Qwen model, a full disk, backups that
stopped. Each check here returns a warning in plain words for the website, which shows it next to
the "Connected" lamp, instead of the answers just getting worse.

    uv run python -m ragsale.deploy_check      # print the checks
"""
import json
import os
import shutil
import time
import urllib.request
from pathlib import Path

from .rag.ollama_runtime import qwen_model

ROOT = Path(__file__).resolve().parents[2]
# What v1.23.0 was evaluated with. The Qwen digest is the model file itself: a new
# `ollama pull qwen3:14b` can bring different weights under the same name.
RELEASED_OLLAMA = '0.40.17'
RELEASED_QWEN_DIGEST = 'bdbd181c33f2ed1b31c972991882db3cf4d192569092138a7d29e973cd9debe8'
MIN_FREE_GB = 10        # Uploads are refused below this (an upload, its OCR pages and a backup need room).
BACKUP_MAX_DAYS = 3     # The timer backs up daily; a weekend with the PC off is 3 days.
CACHE_SECONDS = 60
_cache = {'at': 0.0, 'warnings': []}


def free_gb(path=ROOT):
    return shutil.disk_usage(path).free / 1024 ** 3


def _ollama(path, timeout=2):
    base = os.getenv('OLLAMA_BASE_URL', 'http://127.0.0.1:11434').rstrip('/')
    with urllib.request.urlopen(base + path, timeout=timeout) as response:
        return json.load(response)


def _backup_days():
    from .backup import BACKUP_DIR, PREFIX
    newest = max((p.stat().st_mtime for p in Path(BACKUP_DIR).glob(f'{PREFIX}*.tar.gz')), default=None)
    return None if newest is None else (time.time() - newest) / 86400


def check():
    """A list of warnings, each {'code', 'message'}; empty when everything is as released."""
    warnings = []
    free = free_gb()
    if free < MIN_FREE_GB:
        warnings.append({'code': 'disk_full', 'message': f'The disk is almost full ({free:.0f} GB left): new uploads '
                         f'are refused until at least {MIN_FREE_GB} GB is free. Delete old files on this PC.'})
    days = _backup_days()
    if days is None or days > BACKUP_MAX_DAYS:
        warnings.append({'code': 'backup_old', 'message': 'No backup in the last ' f'{BACKUP_MAX_DAYS} days'
                         + ('' if days is None else f' (the newest is {days:.0f} days old)')
                         + '. Check the daily backup: journalctl --user -u ragsale-backup -n 30'})
    try:
        version = _ollama('/api/version').get('version')
        models = {m['name']: m.get('digest') for m in _ollama('/api/tags').get('models', [])}
    except (OSError, ValueError) as error:
        warnings.append({'code': 'ollama_down', 'message': f'Ollama (it runs Qwen) does not answer ({error}). '
                         'Questions will fail; restart the PC or run: sudo systemctl restart ollama'})
        return warnings
    if version != RELEASED_OLLAMA:
        warnings.append({'code': 'ollama_changed', 'message': f'Ollama is version {version}, RagSale was tested with '
                         f'{RELEASED_OLLAMA}: answers and speed may differ. Reinstall Ollama {RELEASED_OLLAMA} '
                         '(README.md, "Run it").'})
    name = qwen_model()
    digest = models.get(name) or models.get(name + ':latest')
    if digest is None:
        warnings.append({'code': 'qwen_missing', 'message': f'The Qwen model "{name}" is not in Ollama: '
                         'questions will fail.'})
    elif digest != RELEASED_QWEN_DIGEST:
        warnings.append({'code': 'qwen_changed', 'message': f'The Qwen model "{name}" is not the file RagSale was '
                         'tested with (it was downloaded again or replaced): answers may differ.'})
    return warnings


def cached_warnings():
    """check(), at most once a minute: the website asks with every health check."""
    if time.monotonic() - _cache['at'] > CACHE_SECONDS:
        try:
            _cache['warnings'] = check()
        except Exception as error:  # A broken check must not take the health route down.
            _cache['warnings'] = [{'code': 'check_failed', 'message': f'The self-check failed: {error}'}]
        _cache['at'] = time.monotonic()
    return _cache['warnings']


if __name__ == '__main__':
    found = check()
    for warning in found:
        print(f"[{warning['code']}] {warning['message']}")
    print('All checks pass.' if not found else f'{len(found)} warning(s).')
