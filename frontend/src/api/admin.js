// The admin page's calls (src/ragsale/api/admin.py). The login is an HttpOnly cookie, sent automatically.
async function call(url, method = 'GET', body) {
  const response = await fetch(url, {
    method,
    headers: body ? { 'Content-Type': 'application/json' } : undefined,
    body: body ? JSON.stringify(body) : undefined,
    credentials: 'same-origin',
  });
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const error = new Error(typeof data?.detail === 'string' ? data.detail : `The server answered ${response.status}.`);
    error.status = response.status;
    throw error;
  }
  return data;
}

export const getSession = () => call('/api/admin/session');
export const logIn = password => call('/api/admin/login', 'POST', { password });
export const logOut = () => call('/api/admin/logout', 'POST');
export const getFiles = () => call('/api/admin/files');
export const getRemoved = () => call('/api/admin/removed');
export const getStatus = () => call('/api/admin/status');
export const getDownVotes = () => call('/api/feedback?rating=down&limit=200');
export const removeFile = id => call(`/api/admin/files/${encodeURIComponent(id)}`, 'DELETE');
export const restoreFile = id => call(`/api/admin/removed/${encodeURIComponent(id)}/restore`, 'POST');
export const setKind = (id, kind) => call(`/api/documents/${encodeURIComponent(id)}/kind`, 'PUT', { kind });
export const renameProject = (id, name) => call(`/api/projects/${encodeURIComponent(id)}/name`, 'PUT', { project_name: name });
export const moveToProject = (ids, name) => call('/api/projects/group', 'POST', { document_ids: ids, project_name: name });
export const ungroup = id => call(`/api/documents/${encodeURIComponent(id)}/project`, 'DELETE');
