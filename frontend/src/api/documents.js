export async function uploadDocument(file) {
  const formData = new FormData();
  // 'file' must match the FastAPI parameter name.
  formData.append('file', file);
  const response = await fetch('/api/documents/upload', {
    method: 'POST',
    body: formData,
    // The browser sets multipart/form-data and its boundary automatically.
  });
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    if ([502, 503, 504].includes(response.status) && typeof data?.detail !== 'string') {
      throw new Error('Cannot reach the RagSale backend. Start FastAPI on port 8000, then retry the failed files.');
    }
    throw new Error(typeof data?.detail === 'string' ? data.detail : 'Upload failed. Please try again.');
  }
  // 'queued' = saved; the server indexes it in the background (see watchJobs).
  // 'duplicate' = identical file already indexed or queued, so nothing was added.
  if (!['queued', 'duplicate'].includes(data?.status)) throw new Error('Unexpected upload response.');
  return data;
}

// The server's limits ({ max_bytes, max_pages }); null if they cannot be read.
export async function getLimits(signal) {
  try {
    const response = await fetch('/api/documents/limits', { signal });
    return response.ok ? await response.json() : null;
  } catch {
    return null;
  }
}

// maxBytes: refuse larger files before sending them (the server checks again).
export async function uploadDocuments(files, onProgress = () => {}, { maxBytes } = {}) {
  const results = [];
  // Files are sent one after another; each answer comes back as soon as the file is
  // saved, and the server indexes the queue in the background.
  for (const [index, file] of files.entries()) {
    let result;
    if (!file.name.toLowerCase().endsWith('.pdf')) {
      result = { status: 'error', error: 'Please select a PDF file.' };
    } else if (file.size === 0) {
      result = { status: 'error', error: 'The file is empty.' };
    } else if (maxBytes && file.size > maxBytes) {
      result = { status: 'error', error: `PDF must be ${Math.floor(maxBytes / 1048576)} MiB or smaller.` };
    } else {
      onProgress(index, { status: 'uploading' });
      try {
        const data = await uploadDocument(file);
        result = { status: data.status === 'duplicate' ? 'ready' : 'queued', result: data };
      } catch (error) {
        result = { status: 'error', error: error instanceof TypeError
          ? 'Cannot reach the backend. Check that FastAPI is running.' : error.message };
      }
    }
    results.push(result);
    onProgress(index, result);
  }
  return results;
}

export async function getJobs(ids, signal) {
  const query = ids ? `?ids=${ids.map(encodeURIComponent).join(',')}` : '';
  const response = await fetch(`/api/documents/jobs${query}`, { signal });
  if (!response.ok) throw new Error('Could not read upload progress.');
  return response.json();
}

const pause = (ms, signal) => new Promise(resolve => {
  const timer = setTimeout(resolve, ms);
  signal?.addEventListener('abort', () => { clearTimeout(timer); resolve(); }, { once: true });
});

// Ask the server about queued files until each is ready or failed. Indexing continues
// on the server whether or not anyone watches, so a failed check is simply retried.
export async function watchJobs(ids, onUpdate = () => {}, { interval = 3000, signal, onError = () => {} } = {}) {
  const pending = new Set(ids);
  while (pending.size && !signal?.aborted) {
    try {
      const jobs = await getJobs([...pending], signal);
      const listed = new Set(jobs.map(job => job.document_id));
      for (const job of jobs) {
        onUpdate(job);
        if (job.status === 'ready' || job.status === 'failed') pending.delete(job.document_id);
      }
      for (const id of [...pending]) if (!listed.has(id)) pending.delete(id);  // No longer tracked.
    } catch (error) {
      if (signal?.aborted) break;
      onError(error);
    }
    if (pending.size) await pause(interval, signal);
  }
}
