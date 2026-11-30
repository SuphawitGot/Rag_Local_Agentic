import { useEffect, useRef, useState } from 'react';
import { getJobs, getLimits, uploadDocuments, watchJobs } from '../api/documents';

// Show only what needs attention; "info" (older-upload notes) stays quiet.
function healthIssues(result) {
  return (result?.health?.issues ?? []).filter(issue => issue.level === 'warning' || issue.level === 'fail');
}

const FINISHED = ['ready', 'failed', 'error'];
const ACTIVE = ['waiting', 'uploading', 'queued', 'processing'];

function rowFromJob(job) {
  return { name: job.filename, status: job.status, job, error: job.error ?? undefined,
           result: { document_id: job.document_id, same_name_document_ids: job.same_name_document_ids } };
}

// Tower-light colours: green done, amber working, red failed.
function lamp(row) {
  if (row.result?.status === 'duplicate' || row.status === 'ready') return 'ok';
  if (row.status === 'failed' || row.status === 'error') return 'ng';
  return ACTIVE.includes(row.status) && row.status !== 'waiting' ? 'busy' : '';
}

function statusText(row) {
  if (row.status === 'waiting') return 'Selected';
  if (row.status === 'uploading') return 'Sending…';
  if (row.result?.status === 'duplicate') return 'Already uploaded, skipped';
  if (row.status === 'queued') {
    const place = row.job?.queue_position;
    return place ? `Waiting on the server (${place === 1 ? 'next' : `number ${place} in line`})` : 'Waiting on the server';
  }
  if (row.status === 'processing') return 'Reading the PDF…';
  if (row.status === 'ready') return 'Ready to search';
  return 'Failed';
}

// The upload dialog. It stays mounted while closed, so progress keeps updating and the
// header can show how many files are still being read.
export default function FileUpload({ open, onClose, onActivity = () => {} }) {
  const dialog = useRef(null);
  const input = useRef(null);
  const busy = useRef(false);
  const watching = useRef(null);
  const [files, setFiles] = useState([]);
  const [rows, setRows] = useState([]);
  const [uploading, setUploading] = useState(false);
  const [over, setOver] = useState(false);
  const [progressError, setProgressError] = useState('');
  const [limits, setLimits] = useState(null);
  const finished = rows.filter(row => FINISHED.includes(row.status)).length;
  const skipped = rows.filter(row => row.result?.status === 'duplicate').length;
  const ready = rows.filter(row => row.status === 'ready').length - skipped;
  const failed = rows.filter(row => row.status === 'failed' || row.status === 'error').length;
  const working = rows.filter(row => ['uploading', 'queued', 'processing'].includes(row.status)).length;

  useEffect(() => { onActivity(working); }, [working, onActivity]);

  useEffect(() => {
    const node = dialog.current;
    if (open && !node.open) node.showModal();
    if (!open && node.open) node.close();
  }, [open]);

  function watch(ids) {
    watching.current?.abort();
    const controller = new AbortController();
    watching.current = controller;
    watchJobs(ids, job => {
      setProgressError('');
      setRows(current => current.map(row => row.result?.document_id === job.document_id && row.result?.status !== 'duplicate'
        ? { ...row, status: job.status, job, error: job.error ?? undefined } : row));
    }, { signal: controller.signal, onError: () => setProgressError('Cannot reach the server right now; trying again. Files keep processing there.') });
  }

  // Files keep processing on the server after the page closes: show unfinished ones again.
  useEffect(() => {
    const controller = new AbortController();
    getLimits(controller.signal).then(found => found && setLimits(found));
    getJobs(undefined, controller.signal).then(jobs => {
      const active = jobs.filter(job => job.status === 'queued' || job.status === 'processing').reverse();
      if (!active.length) return;
      setRows(current => current.length ? current : active.map(rowFromJob));
      watch(active.map(job => job.document_id));
    }).catch(() => {});
    return () => { controller.abort(); watching.current?.abort(); };
  }, []);

  function choose(list) {
    const selected = Array.from(list ?? []);
    if (!selected.length || uploading) return;
    setFiles(selected);
    setRows(selected.map(file => ({ name: file.name, status: 'waiting' })));
  }

  async function submit(event) {
    event.preventDefault();
    if (!files.length || busy.current) return;
    busy.current = true;
    setUploading(true);
    try {
      const results = await uploadDocuments(files, (index, update) => {
        setRows(current => current.map((row, i) => i === index ? { ...row, ...update } : row));
      }, { maxBytes: limits?.max_bytes });
      watch(results.filter(r => r.status === 'queued').map(r => r.result.document_id));
      setFiles([]);
      input.current.value = '';
    } finally {
      busy.current = false;
      setUploading(false);
    }
  }

  const limitText = limits ? `PDF only, up to ${Math.floor(limits.max_bytes / 1048576)} MB and ${limits.max_pages} pages each.` : 'PDF only.';
  return <dialog ref={dialog} className="upload-dialog" aria-labelledby="upload-heading" onClose={onClose}>
    <div className="dialog-head">
      <h2 id="upload-heading">Upload project PDFs</h2>
      <button type="button" className="btn-quiet" onClick={onClose}>Close</button>
    </div>
    <div className="dialog-body">
      <form onSubmit={submit} aria-busy={uploading}>
        <label className={`dropzone${over ? ' over' : ''}`}
          onDragOver={event => { event.preventDefault(); setOver(true); }}
          onDragLeave={() => setOver(false)}
          onDrop={event => { event.preventDefault(); setOver(false); choose(event.dataTransfer.files); }}>
          <strong>{files.length ? `${files.length} PDF${files.length === 1 ? '' : 's'} selected` : 'Drop PDFs here or choose files'}</strong>
          <small>{limitText}</small>
          <input ref={input} type="file" accept=".pdf,application/pdf" multiple disabled={uploading}
            aria-describedby="upload-help" onChange={event => choose(event.target.files)} />
        </label>
        <p id="upload-help" className="help" style={{ marginTop: 10 }}>
          After sending you can close this window or the page: the server keeps reading the files, and they become searchable when ready.</p>
        <div style={{ marginTop: 12 }}><button type="submit" className="btn-primary" disabled={!files.length || uploading}>
          {uploading ? `Sending ${Math.min(rows.filter(r => r.status !== 'waiting' && r.status !== 'uploading').length + 1, rows.length)} of ${rows.length}…`
            : `Upload ${files.length || ''} PDF${files.length === 1 ? '' : 's'}`}
        </button></div>
      </form>
      {rows.length > 0 && <>
        <p className="upload-summary" role="status">{finished} of {rows.length} done · {ready} ready
          {skipped ? ` · ${skipped} already uploaded` : ''}{failed ? ` · ${failed} failed` : ''}
          {working && !uploading ? ' · still reading on the server' : ''}</p>
        <progress value={finished} max={rows.length} aria-label="Files processed" />
        {progressError && <p className="upload-warning">{progressError}</p>}
        <ul className="upload-rows">
          {rows.map((row, index) => <li key={index}>
            <span className={`lamp ${lamp(row)}`} aria-hidden="true" />
            <span><span className="row-name" translate="no">{row.name}</span> <span className="row-status">· {statusText(row)}</span></span>
            {row.error && <p className="upload-error">{row.error}</p>}
            {row.result?.status === 'duplicate' && <p>This exact file is already uploaded as {row.result.filename}. Nothing was added.</p>}
            {row.result?.same_name_document_ids?.length > 0 && <p>Another file has this name. Both are kept; questions that name it will ask which one you mean.</p>}
            {row.status === 'ready' && row.job?.result && <p className="row-status">{row.job.result.text_pages} pages read
              {row.job.result.ocr_pages ? ` (${row.job.result.ocr_pages} by OCR)` : ''}</p>}
            {healthIssues(row.job?.result).map(issue => <p key={issue.code} className={issue.level === 'fail' ? 'upload-error' : 'upload-warning'}>
              {issue.level === 'fail' ? 'Problem' : 'Warning'}: {issue.message}</p>)}
          </li>)}
        </ul>
        {!uploading && failed > 0 && <p className="help">The other files were processed. Fix the failed files, then select only those to try again.</p>}
      </>}
    </div>
  </dialog>;
}
