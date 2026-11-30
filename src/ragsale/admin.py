"""The admin password and login sessions for the admin page (/admin).

RagSale has no user accounts: everyone on the office network asks and uploads. Changes that affect
everybody (remove or restore a file, rename or group projects, mark a manual) need the one admin
password, set on the RagSale PC and held by one person in the company (2026-11-26).

    uv run python -m ragsale.admin --set-password    # set or reset it (asks twice, never echoed)
    uv run python -m ragsale.admin --status          # is one set?

The password is stored as a salted scrypt hash in data/admin.json, never in the code or Git.
A login lasts SESSION_HOURS; sessions live in memory, so a restart logs everybody out. After
MAX_FAILURES wrong passwords from one address, that address waits LOCK_SECONDS.
"""
import argparse
import getpass
import hashlib
import hmac
import json
import os
import secrets
import sys
import time
from pathlib import Path
from threading import Lock

from .rag import projects as project_store

MIN_LENGTH = 4
SESSION_HOURS = 12
MAX_FAILURES = 5
LOCK_SECONDS = 300
_sessions, _failures, _lock = {}, {}, Lock()


class TooManyAttempts(Exception):
    pass


def password_file():
    return Path(project_store.PROJECT_DB).parent / 'admin.json'


def _hash(password, salt):
    return hashlib.scrypt(password.encode(), salt=salt, n=2 ** 14, r=8, p=1).hex()


def password_set():
    return password_file().is_file()


def set_password(password):
    if len(password) < MIN_LENGTH:
        raise ValueError(f'The password needs at least {MIN_LENGTH} characters.')
    salt = os.urandom(16)
    path = password_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'salt': salt.hex(), 'scrypt': _hash(password, salt),
                                'set_at': time.strftime('%Y-%m-%d %H:%M')}))
    path.chmod(0o600)
    with _lock:
        _sessions.clear()  # A new password logs out every open admin page.


def check_password(password):
    if not password_set():
        return False
    stored = json.loads(password_file().read_text())
    return hmac.compare_digest(_hash(password, bytes.fromhex(stored['salt'])), stored['scrypt'])


def login(password, client=''):
    """A new session token, or None for a wrong password; TooManyAttempts after repeated failures."""
    now = time.time()
    with _lock:
        recent = [t for t in _failures.get(client, []) if now - t < LOCK_SECONDS]
        _failures[client] = recent
        if len(recent) >= MAX_FAILURES:
            raise TooManyAttempts(f'Too many wrong passwords. Try again in {LOCK_SECONDS // 60} minutes.')
    if not check_password(password):
        with _lock:
            _failures.setdefault(client, []).append(now)
        return None
    token = secrets.token_urlsafe(32)
    with _lock:
        _failures.pop(client, None)
        _sessions[token] = now + SESSION_HOURS * 3600
    return token


def valid(token):
    if not token:
        return False
    with _lock:
        expires = _sessions.get(token)
        if expires is None or expires < time.time():
            _sessions.pop(token, None)
            return False
        return True


def logout(token):
    with _lock:
        _sessions.pop(token, None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    which = parser.add_mutually_exclusive_group(required=True)
    which.add_argument('--set-password', action='store_true', help='Set or reset the admin password')
    which.add_argument('--status', action='store_true', help='Say whether an admin password is set')
    args = parser.parse_args(argv)
    if args.status:
        print('An admin password is set.' if password_set() else 'No admin password yet: the admin page is locked.')
        return 0
    first = getpass.getpass('New admin password: ')
    if first != getpass.getpass('Again: '):
        print('The two passwords differ; nothing changed.')
        return 1
    try:
        set_password(first)
    except ValueError as error:
        print(error)
        return 1
    print('Admin password set. Restart RagSale if the admin page was open (old logins are ended).')
    return 0


if __name__ == '__main__':
    sys.exit(main())
