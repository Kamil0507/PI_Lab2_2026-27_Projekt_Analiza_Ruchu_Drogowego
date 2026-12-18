import { lazy, Suspense, useCallback, useEffect, useRef, useState, useSyncExternalStore } from 'react'
import {
  Alert, AppBar, Box, Button, CircularProgress, MenuItem, Snackbar, Tab, Tabs, TextField, Toolbar, Typography,
} from '@mui/material'
import EditLocationAltIcon from '@mui/icons-material/EditLocationAlt'
import InsightsIcon from '@mui/icons-material/Insights'
import MapIcon from '@mui/icons-material/Map'
import StraightenIcon from '@mui/icons-material/Straighten'
import VideocamIcon from '@mui/icons-material/Videocam'
import { api, connection } from './api'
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

// Pasek widoczny, dopóki backend nie odpowiada; co 5 s próbujemy ponownie, a po powrocie odświeżamy dane.
function useBackendOnline(onBack) {
  const online = useSyncExternalStore(connection.subscribe, () => connection.online)
  useEffect(() => {
    if (online) return undefined
    const t = setInterval(() => { api.models().catch(() => {}) }, 5000)
    return () => clearInterval(t)
  }, [online])
  useEffect(() => connection.subscribe((v) => { if (v) onBack() }), [onBack])
  return online
}

const TAB_IDS = TABS.map((t) => t.id)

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
  const [tab, setTabRaw] = useState(() => {
    const t = localStorage.getItem('tab')
    return TAB_IDS.includes(t) ? t : 'analysis'
  })
  const [cameras, setCameras] = useState([])
  const [cameraId, setCameraIdRaw] = useState(() => localStorage.getItem('cameraId') || '')
  // edytory zgłaszają niezapisane zmiany – przed ich porzuceniem pytamy użytkownika
  const editorDirty = useRef(false)
  const onDirty = useCallback((v) => { editorDirty.current = v }, [])
  const confirmLeave = () =>
    !editorDirty.current || window.confirm('Masz niezapisane zmiany w edytorze. Porzucić je?')
  const setTab = (v) => {
    if (!confirmLeave()) return
    setTabRaw(v)
    localStorage.setItem('tab', v)
  }
  const setCameraId = (v) => { if (confirmLeave()) setCameraIdRaw(v) }
  const [sid, setSid] = useState(null)
  const [error, setError] = useState(null)
  const [loadFailed, setLoadFailed] = useState(false)
  const [loaded, setLoaded] = useState(false)
  const live = useSession(sid)

  const loadCameras = useCallback(async () => {
    try {
      // kamery oznaczone "hidden" (szablony) nie trafiają do GUI
      const list = (await api.cameras()).filter((c) => !c.hidden)
      setCameras(list)
      setLoadFailed(false)
      setLoaded(true)
      // domyślnie: pierwsza kamera ze strefami
      const preferred = list.find((c) => c.zones.length) || list[0]
      setCameraIdRaw((cur) => (list.some((c) => c.camera_id === cur) ? cur : preferred?.camera_id || ''))
    } catch (e) {
      setLoadFailed(true)
      if (connection.online) setError(`Nie udało się pobrać listy kamer: ${e.message}`)
    }
  }, [])
  // po powrocie backendu: świeża lista kamer i ponowne podpięcie pod sesję (np. po restarcie serwera)
  const [reconnectTick, setReconnectTick] = useState(0)
  const onBackendBack = useCallback(() => { loadCameras(); setReconnectTick((n) => n + 1) }, [loadCameras])
  const online = useBackendOnline(onBackendBack)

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
  }, [cameraId, reconnectTick])

  const camera = cameras.find((c) => c.camera_id === cameraId)

  return (
    // na telefonie przewija się cała strona (nagłówek i pasek sterowania zajmowały prawie połowę ekranu);
    // od szerokości md nagłówek stoi, a przewija się tylko treść
    <Box sx={{ display: 'flex', flexDirection: 'column', height: { xs: 'auto', md: '100%' }, minHeight: '100%' }}>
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

      {!online && (
        <Alert severity="warning" variant="filled" square role="status">
          Brak połączenia z serwerem analizy (backend). Ponawiam próbę co 5 s… Uruchom serwer: <code>uvicorn backend.main:app</code>
        </Alert>
      )}

      {!['zones', 'calib'].includes(tab) && camera && (
        <ControlBar camera={camera} session={live?.session} fps={live?.fps} onStarted={setSid} onError={setError} />
      )}

      <Snackbar open={!!error} anchorOrigin={{ vertical: 'top', horizontal: 'center' }}
                onClose={(_, reason) => { if (reason !== 'clickaway') setError(null) }}>
        <Alert severity="error" variant="filled" onClose={() => setError(null)} sx={{ maxWidth: 720, alignItems: 'center' }}>
          {error}
        </Alert>
      </Snackbar>

      <Box component="main" sx={{ flex: 1, minHeight: 0, overflow: { xs: 'visible', md: 'auto' }, p: { xs: 1.5, sm: 2 } }}>
        {!loaded && !loadFailed && <Loading text="Ładowanie kamer…" />}
        {!camera && loadFailed && (
          <Box sx={{ textAlign: 'center', py: 8, color: 'text.secondary' }}>
            <Typography sx={{ mb: 2 }}>Nie udało się wczytać kamer.</Typography>
            <Button variant="outlined" onClick={loadCameras}>Spróbuj ponownie</Button>
          </Box>
        )}
        {loaded && !cameras.length && (
          <Typography color="text.secondary" align="center" sx={{ py: 8 }}>
            Brak kamer w konfiguracji – dodaj plik kamery w katalogu config/cameras.
          </Typography>
        )}
        <Suspense fallback={<Loading text="Ładowanie widoku…" />}>
          {camera && tab === 'analysis' && <AnalysisView camera={camera} live={live} />}
          {camera && tab === 'gis' && <GisView cameras={cameras} camera={camera} live={live} onSelect={setCameraId} />}
          {camera && tab === 'zones' && (
            <ZoneEditor key={camera.camera_id} camera={camera} onSaved={loadCameras} onError={setError} onDirty={onDirty} />
          )}
          {camera && tab === 'calib' && (
            <CalibrationEditor key={camera.camera_id} camera={camera} onSaved={loadCameras} onError={setError} onDirty={onDirty} />
          )}
        </Suspense>
      </Box>
    </Box>
  )
}
