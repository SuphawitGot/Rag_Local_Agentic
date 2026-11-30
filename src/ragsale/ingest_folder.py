"""Queue every PDF in a folder for indexing: for 100+ files, without the browser.

    uv run python -m ragsale.ingest_folder /path/to/reports           # queue; the backend indexes them
    uv run python -m ragsale.ingest_folder /path/to/reports --watch   # ...and show progress until done
    uv run python -m ragsale.ingest_folder /path/to/reports --run     # backend not running: index here
    uv run python -m ragsale.ingest_folder /path/to/reports --dry-run # only show what would happen
    uv run python -m ragsale.ingest_folder /path/to/reports --group-by-folder  # one project per subfolder

Same rules as the website: identical files (already indexed or queued) are skipped, a
different file with the same name is kept, and files over the size limit or without a
PDF header are skipped with a reason. Queued files are indexed in order by the running
backend, which also resumes them after a restart. Ctrl+C while watching stops only the
watching; indexing continues.

--group-by-folder (implies --recursive): each first-level subfolder is one project named
after the folder ("ACME/2024/report.pdf" -> project "ACME"); files directly in the
folder stay their own project. A file that is already indexed or queued joins its
folder's project too, so existing files can be organised by sorting them into folders.
"""
import argparse
import sys
import time
from pathlib import Path

from .rag import ingest_queue
from .rag.document_files import file_sha256, stored_documents
from .rag.projects import group_documents


def pdf_files(folder, recursive=False):
    pattern = '**/*' if recursive else '*'
    # By name without ".pdf", so "Report.pdf" comes before "Report (copy).pdf": when both are
    # the same file, the original name is the one kept.
    return sorted((p for p in Path(folder).glob(pattern) if p.is_file() and p.suffix.lower() == '.pdf'),
                  key=lambda p: (str(p.parent).casefold(), p.stem.casefold()))


def folder_project(path, folder):
    """The project of a file under --group-by-folder: its first-level subfolder, or None."""
    parts = path.relative_to(folder).parts
    return parts[0] if len(parts) > 1 else None


def queue_folder(folder, recursive=False, dry_run=False, upload_dir=None, report=print, group_by_folder=False):
    """Queue the folder's PDFs; returns {'queued': [document ids], 'duplicate': n, 'skipped': n, 'grouped': n}."""
    indexed = stored_documents(upload_dir or ingest_queue.UPLOAD_DIR)
    seen = {d['sha256']: d['filename'] for d in indexed if d['sha256']}
    seen.update({sha: job['filename'] for sha, job in ingest_queue.pending_fingerprints().items()})
    summary = {'queued': [], 'duplicate': 0, 'skipped': 0, 'grouped': 0}
    for path in pdf_files(folder, recursive or group_by_folder):
        project = folder_project(path, Path(folder)) if group_by_folder else None
        into = f' -> project "{project}"' if project else ''
        content = path.read_bytes()
        reason = ingest_queue.check_pdf(content)
        if reason:
            summary['skipped'] += 1
            report(f'skipped    {path.name}: {reason}')
            continue
        if dry_run:
            sha256 = file_sha256(content)
            if sha256 in seen:
                summary['duplicate'] += 1
                report(f'duplicate  {path.name} (same file as {seen[sha256]}){into}')
            else:
                seen[sha256] = path.name
                summary['queued'].append(path.name)
                report(f'would add  {path.name}{into}')
            continue
        accepted = ingest_queue.submit(content, path.name, indexed, upload_dir, project)
        if accepted['status'] == 'duplicate':
            summary['duplicate'] += 1
            if project:
                # Already uploaded: it still joins its folder's project.
                if accepted.get('pending'):
                    ingest_queue.set_job_project(accepted['document_id'], project)
                else:
                    group_documents([accepted['document_id']], project)
                summary['grouped'] += 1
            report(f'duplicate  {path.name} (same file as {accepted["filename"]}){into}')
            continue
        summary['queued'].append(accepted['document_id'])
        note = ' (another file has this name; both are kept)' if accepted['same_name_document_ids'] else ''
        report(f'queued     {path.name}{note}{into}')
    return summary


def watch(document_ids, interval=5, report=print, clock=time.monotonic, sleep=time.sleep):
    """Print progress until every queued file is ready or failed."""
    start, last = clock(), None
    while True:
        jobs = ingest_queue.jobs(document_ids)
        counts = {status: sum(j['status'] == status for j in jobs) for status in ('ready', 'failed', 'processing', 'queued')}
        line = (f'{clock() - start:7.0f}s  ready {counts["ready"]}/{len(document_ids)} · failed {counts["failed"]}'
                f' · processing {counts["processing"]} · waiting {counts["queued"]}')
        if line.split('  ', 1)[1] != last:
            report(line)
            last = line.split('  ', 1)[1]
        if counts['queued'] + counts['processing'] == 0:
            for job in jobs:
                if job['status'] == 'failed':
                    report(f'failed     {job["filename"]}: {job["error"]}')
            return counts
        sleep(interval)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--recursive', action='store_true', help='Include PDFs in subfolders')
    parser.add_argument('--dry-run', action='store_true', help='Only show what would be queued')
    parser.add_argument('--group-by-folder', action='store_true',
                        help='One project per first-level subfolder (includes subfolders)')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--watch', action='store_true', help='Show progress until every file is done')
    mode.add_argument('--run', action='store_true', help='Index here (use when the backend is not running)')
    args = parser.parse_args(argv)
    if not args.folder.is_dir():
        parser.error(f'{args.folder} is not a folder')
    summary = queue_folder(args.folder, args.recursive, args.dry_run, group_by_folder=args.group_by_folder)
    queued = summary['queued']
    print(f'\n{"Would add" if args.dry_run else "Queued"} {len(queued)} · duplicates {summary["duplicate"]}'
          f' · skipped {summary["skipped"]}' + (f' · existing files grouped {summary["grouped"]}' if summary['grouped'] else ''))
    if args.dry_run or not queued:
        return 0
    if args.run:
        ingest_queue.run_until_empty(on_job=lambda job: print(f'indexing   {job["filename"]}', flush=True))
        counts = watch(queued, interval=0)
    elif args.watch:
        print('Watching progress (Ctrl+C stops watching; indexing continues in the backend).')
        try:
            counts = watch(queued)
        except KeyboardInterrupt:
            print('\nStopped watching. The backend keeps indexing; the website shows progress.')
            return 0
    else:
        print('The running backend indexes them in order; the website shows progress. '
              'Is the backend not running? Start it, or use --run.')
        return 0
    return 1 if counts['failed'] else 0


if __name__ == '__main__':
    sys.exit(main())
