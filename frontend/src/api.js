// Klient API backendu (FastAPI). W trybie dev Vite przekierowuje /api i /ws na :8000.

async function req(method, url, body) {
  const res = await fetch(url, {
    method,
    headers: body ? { 'Content-Type': 'application/json' } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  })
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`
    try {
      const j = await res.json()
      msg = typeof j.detail === 'string' ? j.detail
        : Array.isArray(j.detail) ? j.detail.map((d) => d.msg).join('; ') : JSON.stringify(j.detail)
    } catch { /* odpowiedź bez JSON */ }
    throw new Error(msg)
  }
  return res.json()
}

export const api = {
  cameras: () => req('GET', '/api/cameras'),
  camera: (id) => req('GET', `/api/cameras/${id}`),
  saveCamera: (cfg) => req('PUT', `/api/cameras/${cfg.camera_id}`, cfg),
  refreshSnapshot: (id) => req('POST', `/api/cameras/${id}/snapshot`),
  snapshotUrl: (id, v = 0) => `/api/cameras/${id}/snapshot?v=${v}`,
  videos: () => req('GET', '/api/videos'),
  models: () => req('GET', '/api/models'),
  checkHomography: (id, h) => req('POST', `/api/homography/check?camera_id=${encodeURIComponent(id)}`, h),
  history: (id, params) => req('GET', `/api/cameras/${id}/history?${new URLSearchParams(params)}`),
  sessions: () => req('GET', '/api/sessions'),
  startSession: (body) => req('POST', '/api/sessions', body),
  stopSession: (sid) => req('DELETE', `/api/sessions/${sid}`),
  streamUrl: (sid) => `/api/sessions/${sid}/stream.mjpg`,
  wsUrl: (sid) => `${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/sessions/${sid}`,
}

export const ZONE_TYPES = {
  lane: { label: 'Pas ruchu', color: '#38bdf8' },
  direction: { label: 'Strefa kierunku', color: '#a3a3a3' },
  intersection_box: { label: 'Pole skrzyżowania', color: '#f59e0b' },
  ignore: { label: 'Wykluczona z analizy (logo, zegar…)', color: '#ef4444' },
}

export const EVENT_LABELS = {
  wrong_way: 'Jazda pod prąd',
  intersection_blocking: 'Blokowanie skrzyżowania',
}

export const SEVERITY = {
  low: { label: 'niski', color: '#22c55e' },
  medium: { label: 'średni', color: '#f59e0b' },
  high: { label: 'wysoki', color: '#ef4444' },
}

export const fmtTime = (s) => {
  if (s == null) return '–'
  const m = Math.floor(s / 60)
  const sec = Math.floor(s % 60)
  return `${m}:${String(sec).padStart(2, '0')}`
}
