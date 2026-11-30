import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  getDownVotes, getFiles, getRemoved, getSession, getStatus, logIn, logOut, removeFile,
  renameProject, restoreFile, setKind, ungroup,
} from '../api/admin';
import ThemeToggle from '../components/ThemeToggle';

const TABS = [['files', 'Files'], ['removed', 'Removed files'], ['status', 'Status'], ['feedback', '👎 Feedback']];
const KINDS = [['project', 'Customer project'], ['reference', 'Manual / datasheet']];

function Login({ onDone, passwordSet }) {
  const [password, setPassword] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  async function submit(event) {
    event.preventDefault();
    setBusy(true); setError('');
    try { await logIn(password); onDone(); } catch (e) { setError(e.message); } finally { setBusy(false); }
  }
  return <form className="admin-login" onSubmit={submit}>
    <h2>Admin login</h2>
    {passwordSet === false
      ? <p className="notice error">No admin password is set yet. On the RagSale PC, run
          <code> uv run python -m ragsale.admin --set-password</code></p>
      : <>
        <label htmlFor="admin-password">Password</label>
        <input id="admin-password" type="password" autoComplete="current-password" value={password} autoFocus
          onChange={event => setPassword(event.target.value)} />
        {error && <p className="notice error" role="alert">{error}</p>}
        <button type="submit" className="btn-primary" disabled={busy || !password}>{busy ? 'Checking…' : 'Log in'}</button>
      </>}
    <p className="help">Asking questions and uploading need no login. Removing files and changing projects do.</p>
  </form>;
}

function FileRow({ file, sameProject, onChanged, onError }) {
  const [confirming, setConfirming] = useState(false);
  const [moving, setMoving] = useState(false);
  const [name, setName] = useState(file.project_name);
  const [busy, setBusy] = useState(false);
  async function act(action) {
    setBusy(true);
    try { await action(); await onChanged(); } catch (e) { onError(e.message); } finally { setBusy(false); }
  }
  return <tr>
    <td><a href={`/api/documents/${file.document_id}/file`} target="_blank" rel="noreferrer" translate="no">{file.filename}</a>
      {file.cover_title && <small className="muted"> · cover: {file.cover_title}</small>}</td>
    <td>{moving
      ? <form className="inline-form" onSubmit={event => { event.preventDefault();
          act(() => renameProject(file.project_id, name)).then(() => setMoving(false)); }}>
          <input aria-label="Project name" value={name} onChange={event => setName(event.target.value)} maxLength={120} />
          <button type="submit" className="btn-secondary" disabled={busy || !name.trim()}>Save</button>
          <button type="button" className="btn-quiet" onClick={() => { setMoving(false); setName(file.project_name); }}>Cancel</button>
        </form>
      : <>{file.project_name}{sameProject > 1 && <small className="muted"> ({sameProject} files)</small>}
        <button type="button" className="btn-quiet" disabled={busy} onClick={() => setMoving(true)}
          title="Rename this project. Typing another project's name joins the two.">Rename</button>
        {sameProject > 1 && <button type="button" className="btn-quiet" disabled={busy}
          onClick={() => act(() => ungroup(file.document_id))}>Own project</button>}</>}</td>
    <td><select aria-label={`Kind of ${file.filename}`} value={file.kind} disabled={busy}
      onChange={event => act(() => setKind(file.document_id, event.target.value))}>
      {KINDS.map(([value, label]) => <option key={value} value={value}>{label}</option>)}
    </select>{!file.kind_set_by_hand && <small className="muted"> auto</small>}</td>
    <td className="num">{file.chunks}</td>
    <td>{confirming
      ? <span className="confirm">Remove? It leaves every answer; restorable for 30 days.
          <button type="button" className="btn-danger" disabled={busy}
            onClick={() => act(() => removeFile(file.document_id))}>Remove</button>
          <button type="button" className="btn-quiet" onClick={() => setConfirming(false)}>Cancel</button></span>
      : <button type="button" className="btn-secondary" onClick={() => setConfirming(true)}>Remove…</button>}</td>
  </tr>;
}

function Files({ onError }) {
  const [files, setFiles] = useState(null);
  const [filter, setFilter] = useState('');
  const load = useCallback(() => getFiles().then(setFiles).catch(e => onError(e.message)), [onError]);
  useEffect(() => { load(); }, [load]);
  const counts = useMemo(() => (files || []).reduce((c, f) => ({ ...c, [f.project_id]: (c[f.project_id] || 0) + 1 }), {}), [files]);
  if (!files) return <p>Loading…</p>;
  const shown = files.filter(f => `${f.filename} ${f.project_name} ${f.cover_title || ''}`.toLowerCase().includes(filter.toLowerCase()));
  return <>
    <div className="admin-toolbar">
      <input type="search" placeholder="Find a file or project" aria-label="Find a file or project" value={filter}
        onChange={event => setFilter(event.target.value)} />
      <span className="muted">{shown.length} of {files.length} files</span>
    </div>
    <div className="table-wrap"><table className="admin-table">
      <thead><tr><th>File</th><th>Project</th><th>Kind</th><th className="num">Pieces</th><th /></tr></thead>
      <tbody>{shown.map(f => <FileRow key={f.document_id} file={f} sameProject={counts[f.project_id]} onChanged={load} onError={onError} />)}</tbody>
    </table></div>
  </>;
}

function Removed({ onError }) {
  const [removed, setRemoved] = useState(null);
  const load = useCallback(() => getRemoved().then(setRemoved).catch(e => onError(e.message)), [onError]);
  useEffect(() => { load(); }, [load]);
  if (!removed) return <p>Loading…</p>;
  if (!removed.length) return <p className="muted">Nothing removed in the last 30 days.</p>;
  return <div className="table-wrap"><table className="admin-table">
    <thead><tr><th>File</th><th>Removed</th><th>Deleted for good in</th><th /></tr></thead>
    <tbody>{removed.map(r => <tr key={r.document_id}>
      <td translate="no">{r.filename}</td>
      <td>{new Date(r.removed_at * 1000).toLocaleString()}{r.removed_by && <small className="muted"> from {r.removed_by}</small>}</td>
      <td>{r.days_left} days</td>
      <td><button type="button" className="btn-secondary"
        onClick={() => restoreFile(r.document_id).then(load).catch(e => onError(e.message))}>Restore</button></td>
    </tr>)}</tbody>
  </table></div>;
}

function Status({ onError }) {
  const [status, setStatus] = useState(null);
  useEffect(() => { getStatus().then(setStatus).catch(e => onError(e.message)); }, [onError]);
  if (!status) return <p>Loading…</p>;
  return <>
    {status.warnings.length
      ? <ul className="admin-warnings">{status.warnings.map(w => <li key={w.code}>⚠ {w.message}</li>)}</ul>
      : <p className="notice ok-notice">All self-checks pass: Ollama and Qwen are as tested, the disk has room, backups are recent.</p>}
    <table className="admin-table facts"><tbody>
      <tr><th>Customer projects</th><td>{status.projects}</td></tr>
      <tr><th>Manuals / datasheets</th><td>{status.reference_documents}</td></tr>
      <tr><th>Files</th><td>{status.files} ({status.removed_files} in the trash)</td></tr>
      <tr><th>Disk free</th><td>{status.disk_free_gb} GB of {status.disk_total_gb} GB</td></tr>
      <tr><th>Backups</th><td>{status.backups}, last {status.last_backup ? new Date(status.last_backup).toLocaleString() : 'never'}</td></tr>
    </tbody></table>
  </>;
}

function Feedback({ onError }) {
  const [rows, setRows] = useState(null);
  useEffect(() => { getDownVotes().then(setRows).catch(e => onError(e.message)); }, [onError]);
  if (!rows) return <p>Loading…</p>;
  if (!rows.length) return <p className="muted">No 👎 yet.</p>;
  return <ul className="admin-feedback">{rows.map(r => <li key={r.id}>
    <p><strong>{r.question}</strong> <small className="muted">{new Date(r.created * 1000).toLocaleString()}</small></p>
    {r.comment && <p>“{r.comment}”</p>}
    <details><summary>The answer</summary><p className="answer-text">{r.answer}</p></details>
  </li>)}</ul>;
}

export default function AdminPage() {
  const [session, setSession] = useState(null);
  const [tab, setTab] = useState('files');
  const [error, setError] = useState('');
  const check = useCallback(() => getSession().then(setSession).catch(e => setError(e.message)), []);
  useEffect(() => { check(); }, [check]);
  const onError = useCallback(message => {
    setError(message);
    if (/log in/i.test(message)) check();  // The login ran out (12 hours) or RagSale restarted.
  }, [check]);
  return <div className="app admin">
    <header className="app-header">
      <h1 className="brand">RagSale<span>Admin</span></h1>
      <a className="btn-quiet" href="/">Back to questions</a>
      {session?.logged_in && <button type="button" className="btn-quiet"
        onClick={() => logOut().then(check)}>Log out</button>}
      <ThemeToggle />
    </header>
    <main className="admin-main">
      {error && <div className="notice error" role="alert">{error}
        <button type="button" className="btn-quiet" onClick={() => setError('')}>Dismiss</button></div>}
      {!session ? <p>Loading…</p>
        : !session.logged_in ? <Login passwordSet={session.password_set} onDone={check} />
        : <>
          <nav className="admin-tabs" role="tablist">{TABS.map(([key, label]) =>
            <button key={key} type="button" role="tab" aria-selected={tab === key}
              className={tab === key ? 'active' : ''} onClick={() => { setTab(key); setError(''); }}>{label}</button>)}</nav>
          {tab === 'files' && <Files onError={onError} />}
          {tab === 'removed' && <Removed onError={onError} />}
          {tab === 'status' && <Status onError={onError} />}
          {tab === 'feedback' && <Feedback onError={onError} />}
        </>}
    </main>
  </div>;
}
