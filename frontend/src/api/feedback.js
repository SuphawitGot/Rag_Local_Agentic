async function send(url, method, body) {
  const response = await fetch(url, { method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  if (!response.ok) throw new Error('Could not save your feedback. Please try again.');
  return response.json();
}

// 👍/👎 on one answer, with the question and sources, so a 👎 can be checked later.
export function sendFeedback(message, rating) {
  return send('/api/feedback', 'POST', {
    rating,
    question: message.question,
    answer: message.content,
    sources: (message.sources ?? []).map(s => ({ filename: s.metadata?.filename ?? null, page: s.metadata?.page ?? null,
      project_name: s.metadata?.project_name ?? null, citation: s.citation ?? null })),
    intent: message.intent ?? null,
    seconds: message.elapsedSeconds ?? null,
  });
}

export function sendComment(feedbackId, comment) {
  return send(`/api/feedback/${feedbackId}/comment`, 'PUT', { comment });
}
