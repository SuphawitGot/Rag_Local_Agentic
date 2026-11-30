import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import SourceList from './SourceList';
import TimingDetails from './TimingDetails';
import FeedbackButtons from './FeedbackButtons';
import { downloadReport } from '../api/report';

// Questions that passed the latest evaluation (2026-11-26/27, ids from evaluation/cases), to show what
// can be asked. A new chat shows 2 English and 2 Thai ones, picked at random. "Which projects use a
// PLC?" and "โปรเจคไหนใช้ deep learning บ้าง" were shown until v1.24.3 but failed that evaluation.
const EXAMPLES_EN = [
  'Which projects use a Ring Light?',                                                    // D11
  'Which projects read or check barcodes?',                                              // D5
  'Which projects use Zebra Aurora software?',                                           // D7
  'Which projects are for the pharmaceutical industry?',                                 // H32
  'What is the process cycle time of the ACME auto label inspection?',                  // S3
  'What is the price of the Tray Checker system?',                                     // S6
  'How many cameras does the Nexo snackpack bottle inspection need?',                     // S4
  'What are the price, lead time and warranty of the Tray Checker system?',            // H1
  'Compare the process cycle time of Test Report Decal and Tray Checker',            // C1
  'Compare the lead time of Tray Checker, ACME auto label and the BlueLeaf Data Bridge project', // H9
  'Generate a report for the ACME auto label inspection project',                       // R1
];
const EXAMPLES_TH = [
  'กล้อง BASLER ใช้ใน project ไหนบ้าง',                                                  // D1
  'โปรเจคไหนบ้างที่อ่านบาร์โค้ด',                                                         // D10
  'มีโปรเจคไหนบ้างที่ตรวจสิ่งแปลกปลอม',                                                   // D6
  'โปรเจคไหนบ้างที่ใช้ไฟ backlight',                                                      // H8
  'เปรียบเทียบจำนวนกล้องของ ACME กับ Test Report ยา',                                    // C2
  'Test Report ยา ราคาเท่าไหร่',                                                          // S5
  'ปัญหาของลูกค้าในโปรเจค Data Bridge มีอะไรบ้าง',                                          // H15
  'ระบบตรวจ valve ของ QVX ใช้เลนส์กี่มิล และใช้ไฟแบบไหน',                                // H3
];

function pick(list, count) {
  const copy = [...list];
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy.slice(0, count);
}

function pickExamples() {
  // English first, then Thai, so the two languages read as two pairs.
  return [...pick(EXAMPLES_EN, 2), ...pick(EXAMPLES_TH, 2)];
}

// Two uploads with the same name: tell them apart by upload order, not by an internal ID.
function copyLabel(project, options) {
  const same = options.filter(p => p.project_name === project.project_name);
  return same.length > 1 ? `Upload ${same.indexOf(project) + 1} of ${same.length}` : null;
}

export default function MessageList({ messages = [], searching = false, pendingId, onChooseProjects, onAsk }) {
  const viewport = useRef(null);
  const followLatest = useRef(true);
  const [showLatest, setShowLatest] = useState(false);
  const [examples, setExamples] = useState(pickExamples);
  const empty = messages.length === 0;

  // Fresh examples each time the chat becomes empty again (New chat), not on every render.
  // The first render already picked some; picking again then would swap them after they show.
  const wasEmpty = useRef(empty);
  useEffect(() => {
    if (empty && !wasEmpty.current) setExamples(pickExamples());
    wasEmpty.current = empty;
  }, [empty]);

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
          {examples.map(example => <button key={example} type="button" className="btn-secondary"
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
