import { useState } from 'react';
import { sendComment, sendFeedback } from '../api/feedback';

// One vote per answer. After 👎 an optional "What was wrong?" box; ratings go to the backend
// with the question and sources, so problems can be checked and turned into test cases.
export default function FeedbackButtons({ message }) {
  const [vote, setVote] = useState(null);         // 'up' | 'down' once saved
  const [feedbackId, setFeedbackId] = useState(null);
  const [comment, setComment] = useState('');
  const [state, setState] = useState('idle');     // idle | sending | commented
  const [error, setError] = useState('');

  async function rate(rating) {
    setState('sending');
    setError('');
    try {
      const saved = await sendFeedback(message, rating);
      setVote(rating);
      setFeedbackId(saved.feedback_id);
      setState('idle');
    } catch (err) {
      setError(err.message);
      setState('idle');
    }
  }

  async function submitComment(event) {
    event.preventDefault();
    if (!comment.trim()) return;
    setState('sending');
    setError('');
    try {
      await sendComment(feedbackId, comment.trim());
      setState('commented');
    } catch (err) {
      setError(err.message);
      setState('idle');
    }
  }

  return <div className="feedback">
    {!vote ? <>
      <span>Helpful?</span>
      <button type="button" className="btn-quiet" aria-label="Helpful" title="Helpful"
        disabled={state === 'sending'} onClick={() => rate('up')}>👍</button>
      <button type="button" className="btn-quiet" aria-label="Not helpful" title="Not helpful"
        disabled={state === 'sending'} onClick={() => rate('down')}>👎</button>
    </> : vote === 'up' ? <span>👍 Thanks for the feedback.</span>
      : state === 'commented' ? <span>👎 Thanks, your comment was sent.</span>
      : <form onSubmit={submitComment} className="feedback-comment">
        <label>What was wrong? (optional)
          <textarea name="feedback-comment" autoComplete="off" value={comment} maxLength={1000} rows={2}
            onChange={e => setComment(e.target.value)}
            placeholder="e.g. wrong value, missing equipment, wrong project…" />
        </label>
        <button type="submit" className="btn-secondary" disabled={state === 'sending' || !comment.trim()}>Send comment</button>
      </form>}
    {error && <span className="feedback-error" role="alert">{error}</span>}
  </div>;
}
