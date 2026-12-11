async function req(path, opts = {}) {
  const res = await fetch(path, opts)
  if (!res.ok) {
    const body = await res.text()
    throw new Error(`${res.status}: ${body.slice(0, 200)}`)
  }
  return res.json()
}

const json = (body) => ({
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
})

export const api = {
  search: (body) => req('/api/search', json(body)),
  searchByImage: (file, k = 10) => {
    const fd = new FormData()
    fd.append('file', file)
    return req(`/api/search/by-image?k=${k}`, { method: 'POST', body: fd })
  },
  feedback: (body) => req('/api/feedback', json(body)),
  click: (body) => req('/api/click', json(body)).catch(() => {}),
  documents: () => req('/api/documents'),
  upload: (files) => {
    const fd = new FormData()
    for (const f of files) fd.append('files', f)
    return req('/api/documents', { method: 'POST', body: fd })
  },
  remove: (id) => req(`/api/documents/${id}`, { method: 'DELETE' }),
  stats: () => req('/api/stats'),
  analytics: (days) => req(`/api/analytics?days=${days}`),
  evaluation: () => req('/api/evaluation'),
}

// A stable anonymous id per browser, used for personalisation and feedback.
export function userId() {
  let id = localStorage.getItem('omni_user')
  if (!id) {
    id = 'u_' + Math.random().toString(36).slice(2, 10)
    localStorage.setItem('omni_user', id)
  }
  return id
}
