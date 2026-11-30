import { useLayoutEffect, useRef, useState } from 'react';
import SourceList from './SourceList';
import TimingDetails from './TimingDetails';
import FeedbackButtons from './FeedbackButtons';
import { downloadReport } from '../api/report';

// Questions that work on the current documents, in both languages, to show what can be asked.
const EXAMPLES = [
  'Which projects use a PLC?',
  'โปรเจคไหนใช้ deep learning บ้าง',
  'Compare the process cycle time of Test Report Decal and Tray Checker',
  'เปรียบเทียบจำนวนกล้องของ ACME กับ Test Report ยา',
];

// Two uploads with the same name: tell them apart by upload order, not by an internal ID.
function copyLabel(project, options) {
  const same = options.filter(p => p.project_name === project.project_name);
  return same.length > 1 ? `Upload ${same.indexOf(project) + 1} of ${same.length}` : null;
}

export default function MessageList({ messages = [], searching = false, pendingId, onChooseProjects, onAsk }) {
  const viewport = useRef(null);
  const followLatest = useRef(true);
  const [showLatest, setShowLatest] = useState(false);

  function jumpToLatest() {
    const node = viewport.current;
    node.scrollTop = node.scrollHeight;
    followLatest.current = true;
    setShowLatest(false);
  }

  useLayoutEffect(() => {
    // Follow new replies only when the reader is already near the bottom.
    if (followLatest.current || messages[messages.length - 1]?.role === 'user') jumpToLatest();
  }, [messages, searching]);

  function onScroll() {
    const node = viewport.current;
    const nearBottom = node.scrollHeight - node.scrollTop - node.clientHeight < 80;
    followLatest.current = nearBottom;
    setShowLatest(!nearBottom);
  }

  return <div className="conversation-wrap">
    <section ref={viewport} id="conversation" className="conversation" aria-label="Conversation" role="log"
      aria-live="polite" tabIndex={0} onScroll={onScroll}>
      {messages.length === 0 ? <div className="empty">
        <h2>Ask about past projects</h2>
        <p>Answers come from the uploaded project PDFs, with the pages they came from.</p>
        <div className="examples" aria-label="Example questions">
          {EXAMPLES.map(example => <button key={example} type="button" className="btn-secondary"
            disabled={searching} onClick={() => onAsk(example)}>{example}</button>)}
        </div>
      </div> : <div className="column">{messages.map(message => message.role === 'user'
        ? <div key={message.id} className="question"><p><span className="sr-only">You asked: </span>{message.content}</p></div>
        : <article key={message.id} className="turn answer" aria-label="Answer">
          {message.understoodAs && <p className="understood-as">Understood as: {message.understoodAs}</p>}
          <p className="message">{message.content}</p>
          {message.projectOptions?.length > 0 && <div className="choices" aria-label="Choose a project">
            {message.projectOptions.map(project => <button key={project.project_id} type="button" className="btn-secondary"
              disabled={searching || pendingId !== message.id} onClick={() => onChooseProjects([project])}>
              <strong translate="no">{project.project_name}</strong>
              <small translate="no">{project.documents.map(d => d.filename).join(', ')}</small>
              {copyLabel(project, message.projectOptions) && <small>{copyLabel(project, message.projectOptions)}</small>}
            </button>)}
            {message.projectOptions.length > 1 && message.projectOptions.length <= 12 &&
              <button type="button" className="btn-secondary" disabled={searching || pendingId !== message.id}
                onClick={() => onChooseProjects(message.projectOptions)}>Compare these projects</button>}
          </div>}
          {message.suggestions?.length > 0 && <div className="choices" aria-label="Suggested questions">
            {message.suggestions.map(s => <button key={s.question} type="button" className="btn-secondary"
              disabled={searching} title={s.question} onClick={() => onAsk(s.question)}>{s.label}</button>)}
          </div>}
          {message.report && <button type="button" className="btn-secondary report-download"
            onClick={() => downloadReport(message.report)}>Download report (.md)</button>}
          <SourceList sources={message.sources} />
          {message.question && <div className="answer-footer">
            <FeedbackButtons message={message} />
            <TimingDetails timings={message.timings} elapsedSeconds={message.elapsedSeconds} sources={message.sources} />
          </div>}
        </article>)}
        {searching && <div className="turn answer pending" role="status">
          <span className="lamp busy" aria-hidden="true" />Searching the documents and writing the answer…</div>}
      </div>}
    </section>
    {showLatest && <button type="button" className="btn-secondary latest-button" onClick={jumpToLatest}>
      <span aria-hidden="true">↓ </span>Latest messages</button>}
  </div>;
}
