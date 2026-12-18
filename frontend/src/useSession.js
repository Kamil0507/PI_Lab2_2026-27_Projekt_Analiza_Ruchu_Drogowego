import { useEffect, useState } from 'react'
import { api } from './api'

// Subskrypcja stanu sesji analizy przez WebSocket (backend wysyła stan co ~0.5 s).
// Po zakończeniu sesji ostatni stan zostaje na ekranie.
export function useSession(sid) {
  // stan zapamiętany razem z id sesji: po zmianie sesji stary stan nie jest zwracany
  const [state, setState] = useState({ sid: null, data: null })

  useEffect(() => {
    if (!sid) return
    let ws
    let closed = false
    let retry
    // tempo analizy (klatki/s) liczone z przyrostu frames_processed, wygładzone średnią wykładniczą
    let prev = null
    let fps = null

    const connect = () => {
      if (closed) return
      ws = new WebSocket(api.wsUrl(sid))
      ws.onmessage = (e) => {
        const data = JSON.parse(e.data)
        const now = performance.now()
        const frames = data.session?.frames_processed
        if (prev && frames != null && now > prev.t) {
          const inst = (Math.max(0, frames - prev.frames) * 1000) / (now - prev.t)
          fps = fps == null ? inst : 0.7 * fps + 0.3 * inst
        }
        if (frames != null) prev = { t: now, frames }
        data.fps = fps
        setState({ sid, data })
      }
      ws.onclose = () => {
        if (closed) return
        // sesja mogła się skończyć – dociągamy końcowy status; jeśli nadal trwa, łączymy ponownie
        api.sessions()
          .then((list) => {
            if (closed) return
            const s = list.find((x) => x.id === sid)
            if (!s) return
            setState((prev) => (prev.sid === sid && prev.data ? { sid, data: { ...prev.data, session: s } } : prev))
            if (s.status === 'running' || s.status === 'starting') retry = setTimeout(connect, 1000)
          })
          .catch(() => { if (!closed) retry = setTimeout(connect, 2000) })
      }
    }
    connect()
    return () => {
      closed = true
      clearTimeout(retry)
      ws?.close()
    }
  }, [sid])

  return state.sid === sid ? state.data : null
}
