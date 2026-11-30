export async function askQuestion(question, topK = 3, scope = {}) {
  const started = performance.now();
  const response = await fetch('/api/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question, top_k: topK, ...scope }),
  });
  const data = await response.json().catch(() => null);
  // A long answer arrives as a stream with HTTP 200 (api/chat.py); its error is then in the body.
  if (!response.ok || (data?.detail && typeof data?.answer !== 'string')) {
    const detail = data?.detail;
    const message = typeof detail === 'string' ? detail
      : typeof detail?.message === 'string' ? detail.message
      : Array.isArray(detail) ? detail.map(item => item.msg).join('; ')
      : 'Answer generation failed. Please try again.';
    const error = new Error(message);
    error.timings = detail?.timings;
    error.elapsedSeconds = (performance.now() - started) / 1000;
    throw error;
  }
  if (typeof data?.answer !== 'string' || !Array.isArray(data.sources)) throw new Error('Unexpected chat response.');
  // A clarification asks back in words; it may offer project buttons or suggested questions.
  if (data.type === 'clarification' && !data.answer.trim() && !data.project_options?.length
      && !data.suggested_questions?.length) {
    throw new Error('No choices were returned. Please ask again.');
  }
  return { ...data, elapsedSeconds: (performance.now() - started) / 1000 };
}
