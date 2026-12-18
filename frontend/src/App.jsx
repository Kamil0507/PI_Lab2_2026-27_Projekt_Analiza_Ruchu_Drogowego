import { lazy, Suspense, useCallback, useEffect, useState } from 'react'
import {
  Alert, AppBar, Box, CircularProgress, MenuItem, Snackbar, Tab, Tabs, TextField, Toolbar, Typography,
} from '@mui/material'
import EditLocationAltIcon from '@mui/icons-material/EditLocationAlt'
import InsightsIcon from '@mui/icons-material/Insights'
import MapIcon from '@mui/icons-material/Map'
import StraightenIcon from '@mui/icons-material/Straighten'
import VideocamIcon from '@mui/icons-material/Videocam'
import { api } from './api'
import { useSession } from './useSession'
import ControlBar from './components/ControlBar'
import AnalysisView from './components/AnalysisView'

// mapa (Leaflet + Chart.js) i edytor stref ładowane dopiero po wejściu w zakładkę
const GisView = lazy(() => import('./components/GisView'))
const ZoneEditor = lazy(() => import('./components/ZoneEditor'))
const CalibrationEditor = lazy(() => import('./components/CalibrationEditor'))

const TABS = [
  { id: 'analysis', label: 'Analiza', icon: <InsightsIcon fontSize="small" /> },
  { id: 'gis', label: 'Mapa i statystyki', icon: <MapIcon fontSize="small" /> },
  { id: 'zones', label: 'Edytor stref', icon: <EditLocationAltIcon fontSize="small" /> },
  { id: 'calib', label: 'Kalibracja', icon: <StraightenIcon fontSize="small" /> },
]

function Loading({ text }) {
  return (
    <Box sx={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 2, py: 8, color: 'text.secondary' }}>
      <CircularProgress size={22} /> {text}
    </Box>
  )
}

function Brand() {
  return (
    <Box sx={{ display: 'flex', alignItems: 'center', gap: 1.25, mr: 1 }}>
      <Box className="signal" aria-hidden><i /><i /><i /></Box>
      <Typography variant="h6" component="h1" noWrap sx={{ fontSize: 17 }}>
        Analiza ruchu drogowego
      </Typography>
    </Box>
  )
}

export default function App() {
  const [tab, setTab] = useState('analysis')
  const [cameras, setCameras] = useState([])
  const [cameraId, setCameraId] = useState(() => localStorage.getItem('cameraId') || '')
  const [sid, setSid] = useState(null)
  const [error, setError] = useState(null)
  const live = useSession(sid)

  const loadCameras = useCallback(async () => {
    try {
      // kamery oznaczone "hidden" (szablony) nie trafiają do GUI
      const list = (await api.cameras()).filter((c) => !c.hidden)
      setCameras(list)
      // domyślnie: pierwsza kamera ze strefami
      const preferred = list.find((c) => c.zones.length) || list[0]
      setCameraId((cur) => (list.some((c) => c.camera_id === cur) ? cur : preferred?.camera_id || ''))
    } catch (e) {
      setError(`Brak połączenia z backendem (${e.message}). Uruchom: uvicorn backend.main:app`)
    }
  }, [])

  // loadCameras ustawia stan dopiero po odpowiedzi serwera (await) – to synchronizacja z backendem
  // oxlint-disable-next-line react/set-state-in-effect
  useEffect(() => { loadCameras() }, [loadCameras])
  useEffect(() => { if (cameraId) localStorage.setItem('cameraId', cameraId) }, [cameraId])

  // po zmianie kamery podpinamy się pod jej trwającą sesję (jeśli jest)
  useEffect(() => {
    if (!cameraId) return
    let stale = false
    api.sessions().then((list) => {
      if (stale) return // w międzyczasie wybrano inną kamerę
      const running = list.filter((s) => s.camera_id === cameraId && ['running', 'starting'].includes(s.status))
      setSid(running.at(-1)?.id || null)
    }).catch(() => {})
    return () => { stale = true }
  }, [cameraId])

  const camera = cameras.find((c) => c.camera_id === cameraId)

  return (
    <Box sx={{ display: 'flex', flexDirection: 'column', height: '100%' }}>
      <AppBar position="static" elevation={0} color="default">
        <Toolbar sx={{ gap: 2, flexWrap: 'wrap', py: 0.75, minHeight: { md: 64 } }}>
          <Brand />
          <TextField
            select size="small" label="Kamera" value={cameras.length ? cameraId : ''}
            onChange={(e) => setCameraId(e.target.value)}
            sx={{ minWidth: 220, maxWidth: 360, flex: '0 1 auto' }}
            slotProps={{ input: { startAdornment: <VideocamIcon fontSize="small" sx={{ mr: 1, color: 'text.secondary' }} /> } }}
          >
            {cameras.map((c) => (
              <MenuItem key={c.camera_id} value={c.camera_id}>
                {c.name}{c.zones.length ? '' : ' (bez stref)'}
              </MenuItem>
            ))}
          </TextField>
          <Tabs value={tab} onChange={(_, v) => setTab(v)} variant="scrollable" scrollButtons="auto"
                sx={{ ml: 'auto', minHeight: 56 }} aria-label="Widoki">
            {TABS.map((t) => (
              <Tab key={t.id} value={t.id} label={t.label} icon={t.icon} iconPosition="start" />
            ))}
          </Tabs>
        </Toolbar>
      </AppBar>

      {!['zones', 'calib'].includes(tab) && camera && (
        <ControlBar camera={camera} session={live?.session} onStarted={setSid} onError={setError} />
      )}

      <Snackbar open={!!error} anchorOrigin={{ vertical: 'top', horizontal: 'center' }}
                onClose={(_, reason) => { if (reason !== 'clickaway') setError(null) }}>
        <Alert severity="error" variant="filled" onClose={() => setError(null)} sx={{ maxWidth: 720, alignItems: 'center' }}>
          {error}
        </Alert>
      </Snackbar>

      <Box component="main" sx={{ flex: 1, minHeight: 0, overflow: 'auto', p: { xs: 1.5, sm: 2 } }}>
        {!camera && !error && <Loading text="Ładowanie kamer…" />}
        <Suspense fallback={<Loading text="Ładowanie widoku…" />}>
          {camera && tab === 'analysis' && <AnalysisView camera={camera} live={live} />}
          {camera && tab === 'gis' && <GisView cameras={cameras} camera={camera} live={live} onSelect={setCameraId} />}
          {camera && tab === 'zones' && (
            <ZoneEditor key={camera.camera_id} camera={camera} onSaved={loadCameras} onError={setError} />
          )}
          {camera && tab === 'calib' && (
            <CalibrationEditor key={camera.camera_id} camera={camera} onSaved={loadCameras} onError={setError} />
          )}
        </Suspense>
      </Box>
    </Box>
  )
}
