"""Back up and restore everything RagSale has learned from uploads.

    uv run python -m ragsale.backup                       # new backup in backups/, keep the last 10
    uv run python -m ragsale.backup --to /media/usb       # back up to another drive
    uv run python -m ragsale.backup --list                # show backups and what they hold
    uv run python -m ragsale.backup --verify FILE         # check a backup can be restored
    uv run python -m ragsale.backup --restore FILE        # restore (stop the backend first)

A backup is one .tar.gz with chroma_db/ (chunks and vectors), uploads/ (the PDFs) and
data/ (project names, cover titles, upload queue) plus manifest.json. While it runs the
upload queue is paused (uploads still wait in line) and an indexing file is allowed to
finish, so the copy is consistent; SQLite files are copied with SQLite's backup API.
Every new backup is opened and checked before it counts. Restoring never deletes the
current data: it is moved to restore-safety/<time>/ first.
"""
import argparse
import json
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import datetime
from pathlib import Path

from .rag import ingest_queue, vector_store

ROOT = Path(__file__).resolve().parents[2]
BACKUP_DIR = ROOT / 'backups'
PREFIX = 'ragsale-backup-'
KEEP = 10
MIN_KEEP = 2
LOW_DISK_BYTES = 2 * 10 * 1024 ** 3  # Twice deploy_check.MIN_FREE_GB.
WAIT_SECONDS = 600


def _folders():
    """{name in the archive: folder on disk}; read at call time so tests can redirect them."""
    return {'chroma_db': Path(vector_store.DB_PATH), 'uploads': Path(ingest_queue.UPLOAD_DIR),
            'data': Path(ingest_queue.JOB_DB).parent}


def _version():
    try:
        return subprocess.run(['git', 'describe', '--tags', '--always', '--dirty'], cwd=ROOT,
                              capture_output=True, text=True, timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _is_sqlite(path):
    with path.open('rb') as handle:
        return handle.read(16) == b'SQLite format 3\x00'


def _copy_tree(source, target):
    """Copy a folder; SQLite files through SQLite's backup API (a consistent snapshot)."""
    for path in sorted(source.rglob('*')):
        if path.name == 'maintenance.lock' or not path.is_file():
            continue
        destination = target / path.relative_to(source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if _is_sqlite(path):
            with sqlite3.connect(path) as src, sqlite3.connect(destination) as dst:
                src.backup(dst)
            src.close()
            dst.close()
        else:
            shutil.copy2(path, destination)


def _counts(root):
    """What a data folder holds: chunks, documents, saved PDFs, queue jobs."""
    import chromadb
    counts = {'chunks': 0, 'documents': 0, 'pdfs': 0, 'jobs': 0}
    chroma = root / 'chroma_db'
    if chroma.is_dir():
        client = chromadb.PersistentClient(path=str(chroma))
        if vector_store.COLLECTION_NAME in [c.name for c in client.list_collections()]:
            collection = client.get_collection(vector_store.COLLECTION_NAME)
            counts['chunks'] = collection.count()
            metadatas = collection.get(include=['metadatas'])['metadatas'] or []
            counts['documents'] = len({(m or {}).get('document_id') for m in metadatas} - {None})
    if (root / 'uploads').is_dir():
        counts['pdfs'] = sum(1 for _ in (root / 'uploads').glob('*.pdf'))
    jobs = root / 'data' / ingest_queue.JOB_DB.name
    if jobs.is_file():
        with sqlite3.connect(jobs) as db:
            counts['jobs'] = db.execute('SELECT COUNT(*) FROM jobs').fetchone()[0]
        db.close()
    return counts


def _pause_queue(report, wait_seconds):
    """Hold the queue and wait for a file being indexed to finish. Returns the lock path."""
    lock = ingest_queue.pause_file()
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text(str(os.getpid()))
    deadline = time.monotonic() + wait_seconds
    told = False
    while any(j['status'] == 'processing' for j in ingest_queue.jobs()):
        if time.monotonic() > deadline:
            lock.unlink(missing_ok=True)
            raise RuntimeError('A file is still being indexed after waiting; try the backup again later.')
        if not told:
            report('Waiting for the file being indexed to finish (new uploads wait in the queue)...')
            told = True
        time.sleep(2)
    return lock


def create_backup(destination=None, keep=KEEP, report=print, wait_seconds=WAIT_SECONDS):
    """Write, verify and return a new backup archive; older ones beyond `keep` are removed."""
    destination = Path(destination or BACKUP_DIR)
    destination.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    archive = destination / f'{PREFIX}{stamp}.tar.gz'
    count = 1
    while archive.exists():  # Two backups in the same second must not overwrite each other.
        count += 1
        archive = destination / f'{PREFIX}{stamp}-{count}.tar.gz'
    lock = _pause_queue(report, wait_seconds)
    try:
        with tempfile.TemporaryDirectory(prefix='ragsale-backup-') as tmp:
            staging = Path(tmp)
            for name, folder in _folders().items():
                if folder.is_dir():
                    _copy_tree(folder, staging / name)
            lock.unlink(missing_ok=True)  # The copy is done; indexing may continue.
            manifest = {'created': datetime.now().isoformat(timespec='seconds'), 'app_version': _version(),
                        'collection': vector_store.COLLECTION_NAME, **_counts(staging)}
            (staging / 'manifest.json').write_text(json.dumps(manifest, indent=1))
            partial = archive.with_suffix('.partial')
            with tarfile.open(partial, 'w:gz', compresslevel=1) as tar:
                for item in sorted(staging.iterdir()):
                    tar.add(item, arcname=item.name)
            partial.rename(archive)
    finally:
        lock.unlink(missing_ok=True)
    checked = verify_backup(archive)
    if checked != {k: manifest[k] for k in checked}:
        archive.rename(archive.with_suffix('.failed'))
        raise RuntimeError(f'The new backup did not verify: expected {manifest}, found {checked}.')
    # Oldest first by write time: names alone put "...-2.tar.gz" before "....tar.gz".
    backups = sorted(destination.glob(f'{PREFIX}*.tar.gz'), key=lambda p: p.stat().st_mtime_ns)
    for old in backups[:-keep or None]:
        old.unlink()
        report(f'Removed old backup {old.name}')
    # Nobody watches the disk: with hundreds of PDFs, 10 backups can fill it. Older backups give way
    # first, down to the newest MIN_KEEP, before the disk gets as full as deploy_check warns about.
    backups = backups[-keep:] if keep else []
    while len(backups) > MIN_KEEP and shutil.disk_usage(destination).free < LOW_DISK_BYTES:
        old = backups.pop(0)
        old.unlink()
        report(f'Removed old backup {old.name} (the disk is getting full)')
    return archive, manifest


def _safe_extract(archive, target):
    with tarfile.open(archive, 'r:gz') as tar:
        for member in tar.getmembers():
            path = (target / member.name).resolve()
            if not str(path).startswith(str(target.resolve())) or member.issym() or member.islnk():
                raise RuntimeError(f'Unsafe path in backup: {member.name}')
        tar.extractall(target)


def read_manifest(archive):
    with tarfile.open(archive, 'r:gz') as tar:
        return json.load(tar.extractfile('manifest.json'))


def verify_backup(archive):
    """Unpack into a temporary folder and count what it really holds."""
    with tempfile.TemporaryDirectory(prefix='ragsale-verify-') as tmp:
        _safe_extract(Path(archive), Path(tmp))
        for db in Path(tmp).rglob('*.sqlite3'):
            with sqlite3.connect(db) as conn:
                if conn.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
                    raise RuntimeError(f'{db.name} in the backup is damaged.')
            conn.close()
        return _counts(Path(tmp))


def _backend_running(port):
    with socket.socket() as probe:
        probe.settimeout(0.5)
        return probe.connect_ex(('127.0.0.1', port)) == 0


def restore_backup(archive, report=print, port=8000, check_backend=True):
    """Replace the current data with the backup's; the current data is moved aside, not deleted."""
    archive = Path(archive)
    if check_backend and _backend_running(port):
        raise RuntimeError(f'The backend is running on port {port}. Stop it first (Ctrl+C), then restore.')
    manifest = read_manifest(archive)
    checked = verify_backup(archive)
    if checked != {k: manifest[k] for k in checked}:
        raise RuntimeError(f'The backup does not match its manifest: {checked} vs {manifest}.')
    safety = ROOT / 'restore-safety' / datetime.now().strftime('%Y%m%d-%H%M%S')
    with tempfile.TemporaryDirectory(prefix='ragsale-restore-', dir=ROOT) as tmp:
        _safe_extract(archive, Path(tmp))
        for name, folder in _folders().items():
            if folder.exists():
                (safety / name).parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(folder), str(safety / name))
            if (Path(tmp) / name).exists():
                shutil.move(str(Path(tmp) / name), str(folder))
    # Chroma keeps opened databases in memory; forget them so this process reads the restored one.
    from chromadb.api.client import SharedSystemClient
    SharedSystemClient.clear_system_cache()
    report(f'Restored {archive.name}. The previous data is in {safety} (delete it when no longer needed).')
    return safety


def _size(path):
    return f'{path.stat().st_size / 1048576:.1f} MiB'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--list', action='store_true', help='Show existing backups')
    action.add_argument('--verify', type=Path, metavar='FILE', help='Check a backup can be restored')
    action.add_argument('--restore', type=Path, metavar='FILE', help='Restore a backup (backend stopped)')
    parser.add_argument('--to', type=Path, default=BACKUP_DIR, help='Backup folder (default: backups/)')
    parser.add_argument('--keep', type=int, default=KEEP, help=f'Backups to keep in that folder (default {KEEP})')
    parser.add_argument('--port', type=int, default=8000, help='Backend port checked before a restore')
    args = parser.parse_args(argv)
    try:
        if args.list:
            found = sorted(args.to.glob(f'{PREFIX}*.tar.gz'), key=lambda p: p.stat().st_mtime_ns)
            for archive in found:
                m = read_manifest(archive)
                print(f'{archive.name}  {_size(archive):>9}  {m["documents"]} documents, {m["chunks"]} chunks, '
                      f'{m["pdfs"]} PDFs  (app {m.get("app_version")})')
            print(f'{len(found)} backup(s) in {args.to}')
        elif args.verify:
            counts = verify_backup(args.verify)
            expected = read_manifest(args.verify)
            ok = counts == {k: expected[k] for k in counts}
            print(f'{"OK" if ok else "MISMATCH"}: {counts}' + ('' if ok else f' (manifest says {expected})'))
            return 0 if ok else 1
        elif args.restore:
            restore_backup(args.restore, port=args.port)
        else:
            archive, manifest = create_backup(args.to, args.keep)
            print(f'Backup written and verified: {archive} ({_size(archive)})')
            print(f'  {manifest["documents"]} documents, {manifest["chunks"]} chunks, {manifest["pdfs"]} PDFs, '
                  f'{manifest["jobs"]} queue entries, app {manifest["app_version"]}')
            if os.stat(args.to).st_dev == os.stat(vector_store.DB_PATH.parent).st_dev:
                print('  Note: this backup is on the same disk as the data. Copy it to another drive (or use --to) '
                      'to survive a disk failure.')
    except RuntimeError as error:
        print(f'Error: {error}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
