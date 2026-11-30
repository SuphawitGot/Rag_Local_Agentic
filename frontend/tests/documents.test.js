import test from 'node:test';
import assert from 'node:assert/strict';
import { getJobs, getLimits, uploadDocument, uploadDocuments, watchJobs } from '../src/api/documents.js';

test('unavailable development proxy gives an actionable backend error', async t => {
  t.mock.method(globalThis, 'fetch', async () => new Response('', { status: 502 }));
  await assert.rejects(uploadDocument(new File(['pdf'], 'one.pdf')), /Start FastAPI on port 8000/);
});

test('backend service errors retain their specific explanation', async t => {
  t.mock.method(globalThis, 'fetch', async () => new Response(JSON.stringify({ detail: 'Install OCR language packs' }), { status: 503 }));
  await assert.rejects(uploadDocument(new File(['pdf'], 'one.pdf')), /Install OCR language packs/);
});

test('batch waits for each response and continues after a failed PDF', async t => {
  const files = ['one.pdf', 'broken.pdf', 'three.pdf'].map(name => new File(['%PDF-fixture'], name));
  const sent = [];
  let active = 0;
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    assert.equal(url, '/api/documents/upload');
    assert.equal(++active, 1, 'uploads must be sequential');
    const name = options.body.get('file').name;
    sent.push(name);
    await new Promise(resolve => setTimeout(resolve, 5));
    active--;
    return name === 'broken.pdf'
      ? new Response(JSON.stringify({ detail: 'PDF could not be read.' }), { status: 422 })
      : new Response(JSON.stringify({ status: 'queued', filename: name }), { status: 202 });
  });
  const updates = [];
  const result = await uploadDocuments(files, (index, update) => updates.push([index, update.status]));
  assert.deepEqual(sent, files.map(f => f.name));
  assert.deepEqual(result.map(r => r.status), ['queued', 'error', 'queued']);
  assert.equal(result[1].error, 'PDF could not be read.');
  assert.deepEqual(updates, [[0, 'uploading'], [0, 'queued'], [1, 'uploading'], [1, 'error'], [2, 'uploading'], [2, 'queued']]);
});

test('invalid files do not upload; a later valid file still uploads', async t => {
  const fetch = t.mock.method(globalThis, 'fetch', async () => new Response(JSON.stringify({ status: 'queued' })));
  const files = [new File(['text'], 'bad.txt'), new File([], 'empty.pdf'),
    { name: 'large.pdf', size: 50 * 1024 * 1024 + 1 }, new File(['%PDF'], 'valid.PDF')];
  const result = await uploadDocuments(files, () => {}, { maxBytes: 50 * 1024 * 1024 });
  assert.equal(result[2].error, 'PDF must be 50 MiB or smaller.');
  assert.deepEqual(result.map(r => r.status), ['error', 'error', 'error', 'queued']);
  assert.equal(fetch.mock.callCount(), 1);
});

test('network failure is reported without abandoning the remaining files', async t => {
  let count = 0;
  t.mock.method(globalThis, 'fetch', async () => {
    if (++count === 1) throw new TypeError('Failed to fetch');
    return new Response(JSON.stringify({ status: 'queued' }));
  });
  const result = await uploadDocuments([new File(['pdf'], 'one.pdf'), new File(['pdf'], 'two.pdf')]);
  assert.match(result[0].error, /Cannot reach the backend/);
  assert.equal(result[1].status, 'queued');
});

test('duplicate and same-name uploads count as finished, not failed', async t => {
  let n = 0;
  t.mock.method(globalThis, 'fetch', async () => new Response(JSON.stringify(++n === 1
    ? { status: 'duplicate', filename: 'Tray Checker.pdf' }
    : { status: 'queued', same_name_document_ids: ['old'] })));
  const result = await uploadDocuments([new File(['%PDF'], 'a.pdf'), new File(['%PDF'], 'b.pdf')]);
  assert.deepEqual(result.map(r => r.status), ['ready', 'queued']);  // A duplicate needs no indexing.
  assert.deepEqual(result.map(r => r.result.status), ['duplicate', 'queued']);
});

test('watching follows queued files until each is ready or failed, retrying errors', async t => {
  const replies = [
    () => { throw new TypeError('Failed to fetch'); },  // Backend restarting.
    () => [{ document_id: 'a', status: 'queued', queue_position: 1 }, { document_id: 'b', status: 'queued', queue_position: 2 }],
    () => [{ document_id: 'a', status: 'ready', result: { chunks: 3 } }, { document_id: 'b', status: 'processing' }],
    () => [{ document_id: 'b', status: 'failed', error: 'PDF OCR timed out.' }],
  ];
  const asked = [];
  t.mock.method(globalThis, 'fetch', async url => {
    asked.push(url);
    return new Response(JSON.stringify(replies.shift()()));
  });
  const seen = [];
  const errors = [];
  await watchJobs(['a', 'b'], job => seen.push(`${job.document_id}:${job.status}`), { interval: 1, onError: e => errors.push(e) });
  assert.equal(errors.length, 1);
  assert.deepEqual(seen, ['a:queued', 'b:queued', 'a:ready', 'b:processing', 'b:failed']);
  assert.equal(asked.at(-1), '/api/documents/jobs?ids=b');  // Finished files are no longer asked about.
});

test('job list without ids asks for recent jobs', async t => {
  const fetch = t.mock.method(globalThis, 'fetch', async () => new Response('[]'));
  assert.deepEqual(await getJobs(), []);
  assert.equal(fetch.mock.calls[0].arguments[0], '/api/documents/jobs');
});

test('limits come from the server; an unreachable server leaves them unknown', async t => {
  t.mock.method(globalThis, 'fetch', async () => new Response(JSON.stringify({ max_bytes: 52428800, max_pages: 300 })));
  assert.deepEqual(await getLimits(), { max_bytes: 52428800, max_pages: 300 });
  t.mock.method(globalThis, 'fetch', async () => { throw new TypeError('Failed to fetch'); });
  assert.equal(await getLimits(), null);
});
