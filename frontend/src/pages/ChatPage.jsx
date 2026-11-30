import { useCallback, useEffect, useRef, useState } from 'react';
import { askQuestion } from '../api/chat';
import { getHealth } from '../api/client';
import ThemeToggle from '../components/ThemeToggle';
import FileUpload from '../components/FileUpload';
import ChatInput from '../components/ChatInput';
import MessageList from '../components/MessageList';
import TimingDetails from '../components/TimingDetails';

// crypto.randomUUID exists only on secure pages (HTTPS or localhost). Opened over the LAN
// (http://192.168.1.50) it is undefined, and sending a message blanked the page (2026-10-21).
let lastId = 0;
const newId = () => `m${Date.now()}-${++lastId}`;

export default function ChatPage() {
  const [messages, setMessages] = useState([]);
  const [searching, setSearching] = useState(false);
  const [error, setError] = useState('');
  const [errorTiming, setErrorTiming] = useState(null);
  const [lastRequest, setLastRequest] = useState(null);
  const [pending, setPending] = useState(null);
  const [status, setStatus] = useState('checking');  // checking | ok | down
  const [attempt, setAttempt] = useState(0);
  const [warnings, setWarnings] = useState([]);  // Server self-checks (deploy_check.py): Ollama, Qwen, disk, backup.
  const [uploadOpen, setUploadOpen] = useState(false);
  const [working, setWorking] = useState(0);
  const [cleared, setCleared] = useState(null);  // The conversation "New chat" removed, for Undo.
  const undoTimer = useRef(null);
  const onActivity = useCallback(count => setWorking(count), []);
  useEffect(() => {
    const controller = new AbortController();
    setStatus('checking');
    const timeout = setTimeout(() => controller.abort(), 5000);
    let active = true;
    getHealth(controller.signal)
      .then(data => { if (active) { setStatus('ok'); setWarnings(data.warnings || []); } })
      .catch(() => { if (active) setStatus('down'); })
      .finally(() => clearTimeout(timeout));
    // Checked again every 5 minutes: nobody watches the server, so the page is where a problem shows.
    const again = setTimeout(() => setAttempt(value => value + 1), 5 * 60 * 1000);
    return () => { active = false; clearTimeout(timeout); clearTimeout(again); controller.abort(); };
  }, [attempt]);

  async function sendQuestion(question, scope = {}, displayText = question, retry = false) {
    if (searching) return;
    setSearching(true);
    setError('');
    setErrorTiming(null);
    setLastRequest({ question, scope, displayText });
    if (!retry) setMessages(current => [...current, { id: newId(), role: 'user', content: displayText }]);
    try {
      // The last answer's projects, so "summarize that project" knows which one (the backend
      // uses them only when the question points back and names no project).
      const lastAnswer = [...messages].reverse().find(m => m.role === 'assistant' && m.sources?.length);
      const previous = [...new Set((lastAnswer?.sources ?? []).map(s => s.metadata?.project_id).filter(Boolean))];
      // The last answered turns, so "and the lead time?" can be understood (the backend rewrites
      // a follow-up into a full question; earlier answers are never used as evidence).
      const history = messages.filter(m => m.role === 'assistant' && m.question && !m.projectOptions?.length)
        .slice(-3).map(m => ({ question: m.question, answer: (m.content ?? '').slice(0, 4000), asked_back: m.askedBack,
          projects: [...new Set((m.sources ?? []).map(s => s.metadata?.project_name).filter(Boolean))].slice(0, 60) }));
      const withPrevious = previous.length && !scope.selected_project_ids
        ? { ...scope, previous_project_ids: previous.slice(0, 60) } : scope;
      const data = await askQuestion(question, 3, history.length && !scope.selected_project_ids
        ? { ...withPrevious, history } : withPrevious);
      const id = newId();
      // A project button resends the question as it was understood, so it stays a full question.
      // Only project buttons hold the question; suggested questions leave the input free.
      // The button resends the question as understood, which may be a rewrite in another language;
      // the language of what the user typed goes with it.
      setPending(data.type === 'clarification' && data.project_options?.length
        ? { id, question: data.question || question, language: data.answer_language } : null);
      setMessages(current => [...current, {
        id, role: 'assistant',
        content: data.answer,
        sources: data.sources,
        timings: data.timings,
        elapsedSeconds: data.elapsedSeconds,
        projectOptions: data.type === 'clarification' ? data.project_options : [],
        suggestions: data.suggested_questions ?? [],  // "What would you like to know about Hitachi UX?"
        report: data.report ?? null,
        question,                                    // For 👍/👎: what this answer replied to.
        understoodAs: data.understood_as ?? null,     // How a follow-up was read.
        intent: data.agent_coverage?.intent ?? null,
        askedBack: data.reason === 'ask_back',       // "Which project?" in words: the reply completes it.
      }]);
    } catch (err) {
      setErrorTiming({ timings: err.timings, elapsedSeconds: err.elapsedSeconds });
      setError(err instanceof TypeError ? 'Cannot reach the RagSale server. Check that it is running, then try again.' : err.message);
    } finally {
      setSearching(false);
    }
  }

  function chooseProjects(projects) {
    if (!pending || searching) return;
    sendQuestion(pending.question, { selected_project_ids: projects.map(p => p.project_id),
      ...(pending.language ? { answer_language: pending.language } : {}) },
      projects.length > 1 ? `Compare: ${projects.map(p => p.project_name).join(', ')}` : projects[0].project_name);
  }

  function newChat() {
    // Clearing is undoable for 10 seconds instead of asking first.
    setCleared({ messages, pending, lastRequest });
    setMessages([]); setPending(null); setError(''); setLastRequest(null);
    clearTimeout(undoTimer.current);
    undoTimer.current = setTimeout(() => setCleared(null), 10000);
  }

  function undoNewChat() {
    clearTimeout(undoTimer.current);
    setMessages(cleared.messages); setPending(cleared.pending); setLastRequest(cleared.lastRequest);
    setCleared(null);
  }

  useEffect(() => () => clearTimeout(undoTimer.current), []);

  const statusText = { checking: 'Connecting…', ok: 'Connected', down: 'Server not reachable' }[status];
  return <div className="app">
    <a className="skip-link" href="#question">Skip to the question box</a>
    <header className="app-header">
      <h1 className="brand">RagSale<span>Past project documents</span></h1>
      <span className="status" role="status">
        <span className={`lamp ${{ checking: 'busy', ok: 'ok', down: 'ng' }[status]}`} aria-hidden="true" />
        <span className="status-text">{statusText}</span>
        {status === 'ok' ? null : <span className="sr-only">{statusText}</span>}
      </span>
      {status === 'ok' && warnings.length > 0 && <details className="health-warnings">
        <summary><span className="lamp warn" aria-hidden="true" />{warnings.length === 1 ? '1 warning' : `${warnings.length} warnings`}</summary>
        <ul>{warnings.map(w => <li key={w.code}>{w.message}</li>)}</ul>
      </details>}
      {status === 'down' && <button type="button" className="btn-quiet" onClick={() => setAttempt(value => value + 1)}>Retry</button>}
      <button type="button" className="btn-quiet" disabled={searching || !messages.length} onClick={newChat}>New chat</button>
      {/* The header's one main action: filled, with an icon, so it is found at a glance. */}
      <button type="button" className="btn-primary upload-open" onClick={() => setUploadOpen(true)}>
        <svg aria-hidden="true" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor"
          strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
          <path d="M12 16V4M6 10l6-6 6 6M4 20h16" />
        </svg>
        Upload PDFs{working > 0 && <span className="badge" aria-label={`${working} still processing`}>{working}</span>}
      </button>
      <ThemeToggle />
    </header>
    <FileUpload open={uploadOpen} onClose={() => setUploadOpen(false)} onActivity={onActivity} />
    <main className="chat">
      <MessageList messages={messages} searching={searching} pendingId={pending?.id} onChooseProjects={chooseProjects}
        onAsk={question => sendQuestion(question)} />
      <div className="composer-area">
        <div className="column">
          {error && <div className="notice error" role="alert"><span>{error}</span>
            <button type="button" className="btn-secondary" disabled={searching || !lastRequest}
              onClick={() => sendQuestion(lastRequest.question, lastRequest.scope, lastRequest.displayText, true)}>Try again</button>
            {errorTiming && <TimingDetails {...errorTiming} />}</div>}
          {pending && <div className="notice" role="status">Choose a project above to continue your question.
            <button type="button" className="btn-quiet" disabled={searching} onClick={() => { setPending(null); setError(''); }}>
              Ask something else</button></div>}
          <ChatInput onSend={question => sendQuestion(question)} disabled={searching || Boolean(pending)} busy={searching} />
        </div>
      </div>
    </main>
    {cleared && <div className="toast" role="status">Chat cleared
      <button type="button" className="btn-quiet" onClick={undoNewChat}>Undo</button></div>}
  </div>;
}
