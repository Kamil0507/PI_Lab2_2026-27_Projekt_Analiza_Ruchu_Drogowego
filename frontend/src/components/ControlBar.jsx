import { useEffect, useState } from 'react'
import {
  Box, Button, Chip, MenuItem, Paper, TextField, Tooltip, Typography,
} from '@mui/material'
import InsertDriveFileIcon from '@mui/icons-material/InsertDriveFile'
import PlayArrowIcon from '@mui/icons-material/PlayArrow'
import StopIcon from '@mui/icons-material/Stop'
import { api } from '../api'
import { MONO } from '../theme'

const STATUS = {
  starting: 'uruchamianie',
  running: 'analiza trwa',
  stopping: 'zatrzymywanie',
  finished: 'zakończona',
  stopped: 'zatrzymana',
  error: 'błąd',
}
const STATUS_COLOR = { starting: 'info', running: 'success', stopping: 'warning', error: 'error' }

// ostatnie ustawienia formularza zostają po odświeżeniu strony
const stored = (k, def) => localStorage.getItem(`control.${k}`) ?? def
const remember = (k, v) => localStorage.setItem(`control.${k}`, v)
const clampStride = (v) => Math.min(10, Math.max(1, Math.round(Number(v)) || 1))

// Wybór źródła (transmisja / nagranie / zapisane tracki), parametry i start/stop analizy.
export default function ControlBar({ camera, session, fps, onStarted, onError }) {
  const [mode, setModeRaw] = useState(() => stored('mode', 'live'))
  const [videos, setVideos] = useState({ videos: [], tracks: [] })
  const [file, setFile] = useState('')
  const [stride, setStride] = useState(() => stored('stride', '3'))
  const [model, setModelRaw] = useState(() => stored('model', 'yolo26n.pt'))
  const setMode = (v) => { setModeRaw(v); remember('mode', v) }
  const setModel = (v) => { setModelRaw(v); remember('model', v) }
  const [busy, setBusy] = useState(false)
  const [models, setModels] = useState([{ id: 'yolo26n.pt', label: 'YOLO26n (szybki)' }])

  useEffect(() => {
    api.models().then(setModels).catch(() => {})
  }, [])

  useEffect(() => {
    api.videos().then(setVideos).catch(() => {})
  }, [camera.camera_id])

  // kamera bez adresu transmisji nie ma trybu "na żywo" – wtedy domyślnie nagranie
  const effMode = mode === 'live' && !camera.source ? 'video' : mode
  // zapamiętany model mógł zniknąć z serwera
  const effModel = models.some((m) => m.id === model) ? model : models[0]?.id || model
  const files = effMode === 'video' ? videos.videos : effMode === 'replay' ? videos.tracks : []
  // pliki tej kamery na górze listy
  const sorted = [...files].sort((a, b) => b.name.startsWith(camera.camera_id) - a.name.startsWith(camera.camera_id))
  // wybór użytkownika, o ile jest na liście bieżącego trybu; inaczej pierwszy plik tej kamery
  const chosen = sorted.some((f) => f.path === file) ? file : sorted[0]?.path || ''

  const running = session && ['running', 'starting'].includes(session.status)
  // podczas trwającej sesji pokazujemy jej faktyczne źródło, a nie ostatni wybór w formularzu
  const shownMode = running ? (session.replay ? 'replay' : session.source === camera.source ? 'live' : 'video') : effMode
  const runningFile = running ? (session.replay || session.source || '').split(/[\\/]/).pop() : ''

  const start = async () => {
    setBusy(true)
    try {
      const body = { camera_id: camera.camera_id, stride: clampStride(stride), model: effModel }
      if (effMode === 'video') body.source = chosen
      if (effMode === 'replay') body.replay = chosen
      const s = await api.startSession(body)
      onStarted(s.id)
    } catch (e) {
      onError(`Nie udało się uruchomić analizy: ${e.message}`)
    } finally {
      setBusy(false)
    }
  }

  const stop = async () => {
    setBusy(true)
    try { await api.stopSession(session.id) } catch (e) { onError(e.message) } finally { setBusy(false) }
  }

  return (
    <Paper square elevation={0}
           sx={{ display: 'flex', alignItems: 'center', gap: 1.5, flexWrap: 'wrap', px: 2, py: 1.25,
                 borderBottom: 1, borderColor: 'divider', bgcolor: 'background.default' }}>
      <TextField select size="small" label="Źródło" value={shownMode} onChange={(e) => setMode(e.target.value)}
                 disabled={running} sx={{ minWidth: 220 }}>
        <MenuItem value="live" disabled={!camera.source}>Transmisja na żywo</MenuItem>
        <MenuItem value="video">Nagranie</MenuItem>
        <MenuItem value="replay">Zapisane tracki (bez YOLO)</MenuItem>
      </TextField>

      {running && shownMode !== 'live' && (
        <Chip size="small" variant="outlined" icon={<InsertDriveFileIcon />} label={runningFile}
              sx={{ fontFamily: MONO, maxWidth: 320 }} />
      )}
      {!running && effMode !== 'live' && (
        <TextField select size="small" label="Plik" value={chosen} onChange={(e) => setFile(e.target.value)}
                   sx={{ minWidth: 220, maxWidth: 360 }}
                   slotProps={{ select: { displayEmpty: true, renderValue: (v) => (v ? v.split(/[\\/]/).pop() : 'brak plików') } }}>
          {sorted.length === 0 && <MenuItem value="" disabled>brak plików</MenuItem>}
          {sorted.map((f) => <MenuItem key={f.path} value={f.path}>{f.name} ({f.size_mb} MB)</MenuItem>)}
        </TextField>
      )}

      {shownMode !== 'replay' && (
        <>
          <Tooltip title="Przetwarzaj co n-tą klatkę – na słabszym CPU 3–5">
            <TextField type="number" size="small" label="Co n-ta klatka" value={stride}
                       onChange={(e) => setStride(e.target.value)} disabled={running} sx={{ width: 130 }}
                       onBlur={() => { const v = String(clampStride(stride)); setStride(v); remember('stride', v) }}
                       slotProps={{ htmlInput: { min: 1, max: 10 } }} />
          </Tooltip>
          <TextField select size="small" label="Model" value={running && session.model ? session.model : effModel}
                     onChange={(e) => setModel(e.target.value)} disabled={running} sx={{ minWidth: 200 }}>
            {models.map((m) => <MenuItem key={m.id} value={m.id}>{m.label}{m.engine === 'onnx' ? ' · ONNX' : ''}</MenuItem>)}
          </TextField>
        </>
      )}

      {running ? (
        <Button variant="contained" color="error" startIcon={<StopIcon />} onClick={stop} disabled={busy}>
          Zatrzymaj
        </Button>
      ) : (
        <Button variant="contained" color="primary" startIcon={<PlayArrowIcon />} onClick={start}
                disabled={busy || (effMode !== 'live' && !chosen)}>
          Uruchom analizę
        </Button>
      )}

      <Box sx={{ flex: 1 }} />

      {session && (
        <Tooltip title={session.error || ''}>
          <Chip
            color={STATUS_COLOR[session.status] || 'default'}
            variant="outlined"
            icon={<span className={`status-dot ${session.status}`} />}
            label={
              <span>
                {STATUS[session.status] || session.status}
                <Typography component="span" variant="body2" sx={{ fontFamily: MONO, color: 'text.secondary', ml: 0.75 }}>
                  · {session.frames_processed} kl.
                </Typography>
              </span>
            }
          />
        </Tooltip>
      )}
      {running && <Perf session={session} fps={fps} />}
      {session?.error && <Typography variant="body2" color="error">{session.error}</Typography>}
    </Paper>
  )
}

// Wydajność analizy: tempo przetwarzania, klatki odrzucone, bo analiza nie nadążała (tylko na żywo),
// i wznowienia zerwanej transmisji.
function Perf({ session, fps }) {
  const dropped = session.frames_dropped || 0
  const total = dropped + (session.frames_processed || 0)
  const dropPct = total ? (dropped / total) * 100 : 0
  const warn = dropPct > 20
  return (
    <Tooltip title={
      <>
        Tempo analizy: {fps == null ? '–' : fps.toFixed(1)} klatek/s{session.engine ? ` (${session.engine})` : ''}.<br />
        Odrzucone klatki (analiza nie nadążała za transmisją): {dropped} ({dropPct.toFixed(0)}%).
        {warn && <><br />Zwiększ „co n-tą klatkę” albo wybierz lżejszy model.</>}
        {session.reconnects > 0 && <><br />Wznowienia transmisji: {session.reconnects}</>}
      </>
    }>
      <Chip size="small" variant="outlined" color={warn ? 'warning' : 'default'}
            sx={{ fontFamily: MONO }} aria-label="Wydajność analizy"
            label={`${fps == null ? '–' : fps.toFixed(1)} kl/s${dropped ? ` · odrzucone ${dropPct.toFixed(0)}%` : ''}${session.reconnects ? ` · wznowienia ${session.reconnects}` : ''}`} />
    </Tooltip>
  )
}
