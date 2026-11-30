import { useLayoutEffect, useRef, useState } from 'react';

export default function ChatInput({ onSend, disabled = false, busy = disabled }) {
  const [question, setQuestion] = useState('');
  const box = useRef(null);
  // The box grows with the question, up to the CSS max-height, and shrinks again after sending.
  useLayoutEffect(() => {
    const node = box.current;
    node.style.height = 'auto';
    node.style.height = `${node.scrollHeight + 2}px`;
  }, [question]);
  function submit(event) {
    event.preventDefault();
    if (disabled || !question.trim()) return;
    onSend(question.trim());
    setQuestion('');
  }
  return <>
    <form className="composer" onSubmit={submit}>
      <label className="sr-only" htmlFor="question">Your question</label>
      <textarea ref={box} id="question" name="question" autoComplete="off" value={question}
        onChange={event => setQuestion(event.target.value)}
        placeholder="Ask about past projects…" disabled={disabled} rows={1}
        onKeyDown={event => {
          if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
            event.preventDefault();
            event.currentTarget.form.requestSubmit();
          }
        }} maxLength={2000} />
      <button className="btn-primary" disabled={disabled || !question.trim()} type="submit">{busy ? 'Answering…' : 'Ask'}</button>
    </form>
    <p className="composer-hint">Enter to ask · Shift+Enter for a new line · Thai or English</p>
  </>;
}
