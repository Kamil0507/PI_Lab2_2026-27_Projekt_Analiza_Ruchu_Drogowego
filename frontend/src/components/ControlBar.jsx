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
  finished: 'zakończona',
  stopped: 'zatrzymana',
  error: 'błąd',
}
const STATUS_COLOR = { starting: 'info', running: 'success', error: 'error' }

// Wybór źródła (transmisja / nagranie / zapisane tracki), parametry i start/stop analizy.
export default function ControlBar({ camera, session, onStarted, onError }) {
  const [mode, setMode] = useState('live')
  const [videos, setVideos] = useState({ videos: [], tracks: [] })
  const [file, setFile] = useState('')
  const [stride, setStride] = useState(3)
  const [model, setModel] = useState('yolo26n.pt')
  const [busy, setBusy] = useState(false)
  const [models, setModels] = useState([{ id: 'yolo26n.pt', label: 'YOLO26n (szybki)' }])

  useEffect(() => {
    api.models().then(setModels).catch(() => {})
  }, [])

  useEffect(() => {
    api.videos().then(setVideos).catch(() => {})
  }, [camera.camera_id])

  const files = mode === 'video' ? videos.videos : mode === 'replay' ? videos.tracks : []
  // pliki tej kamery na górze listy
  const sorted = [...files].sort((a, b) => b.name.startsWith(camera.camera_id) - a.name.startsWith(camera.camera_id))
  // wybór użytkownika, o ile jest na liście bieżącego trybu; inaczej pierwszy plik tej kamery
  const chosen = sorted.some((f) => f.path === file) ? file : sorted[0]?.path || ''

  const running = session && ['running', 'starting'].includes(session.status)
  // podczas trwającej sesji pokazujemy jej faktyczne źródło, a nie ostatni wybór w formularzu
  const shownMode = running ? (session.replay ? 'replay' : session.source === camera.source ? 'live' : 'video') : mode
  const runningFile = running ? (session.replay || session.source || '').split(/[\\/]/).pop() : ''

  const start = async () => {
    setBusy(true)
    try {
      const body = { camera_id: camera.camera_id, stride: Number(stride), model }
      if (mode === 'video') body.source = chosen
      if (mode === 'replay') body.replay = chosen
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
      {!running && mode !== 'live' && (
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
                       slotProps={{ htmlInput: { min: 1, max: 10 } }} />
          </Tooltip>
          <TextField select size="small" label="Model" value={running && session.model ? session.model : model}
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
                disabled={busy || (mode !== 'live' && !chosen)}>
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
      {session?.error && <Typography variant="body2" color="error">{session.error}</Typography>}
    </Paper>
  )
}
