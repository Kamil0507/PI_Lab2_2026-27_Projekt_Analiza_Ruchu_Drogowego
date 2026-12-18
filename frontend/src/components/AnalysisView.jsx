import { lazy, Suspense, useEffect, useRef, useState } from 'react'
import {
  Alert, Box, Card, CardContent, CardHeader, Chip, LinearProgress, Snackbar, List, ListItem, ListItemText, Tooltip, Typography,
} from '@mui/material'
import { alpha } from '@mui/material/styles'
import DirectionsCarIcon from '@mui/icons-material/DirectionsCar'
import EventNoteIcon from '@mui/icons-material/EventNote'
import TimerIcon from '@mui/icons-material/Timer'
import TrafficIcon from '@mui/icons-material/Traffic'
import WarningAmberIcon from '@mui/icons-material/WarningAmber'
import { api, EVENT_LABELS, SEVERITY, fmtTime } from '../api'
import { COLORS, MONO } from '../theme'
import { Overlay, ZoneShapes } from './ZoneOverlay'

// wykres porównania pasów ładuje Chart.js – osobny fragment, żeby nie spowalniał startu strony
const LaneCompare = lazy(() => import('./LaneCompare'))

export default function AnalysisView({ camera, live }) {
  const modules = live?.modules || {}
  const session = live?.session
  const frame = live?.last_frame
  const anomalies = modules.anomalies || { active: [], history: [] }
  const lanes = modules.lanes?.lanes || []
  const gis = modules.gis

  return (
    <Box className="grid-analysis">
      <Box className="stats">
        <Stat icon={<DirectionsCarIcon />} label="Pojazdy w kadrze" value={frame ? frame.objects.length : '–'} color={COLORS.blue} />
        <Stat icon={<TrafficIcon />} label="Pojazdy od startu" value={gis ? gis.total_vehicles : '–'} color={COLORS.green} />
        <Stat icon={<WarningAmberIcon />} label="Aktywne zdarzenia" value={anomalies.active.length}
              color={COLORS.red} alert={anomalies.active.length > 0} />
        <Stat icon={<TimerIcon />} label="Czas nagrania" value={frame ? fmtTime(frame.ts) : '–'} color={COLORS.accent} />
      </Box>

      <Card className="video-area">
        <CardHeader title="Podgląd" />
        <CardContent>
          <LiveFrame key={camera.camera_id} camera={camera} live={live} session={session} />
        </CardContent>
      </Card>

      <Card className="side">
        <CardHeader
          title="Zdarzenia"
          action={<Chip size="small" icon={<EventNoteIcon />} sx={{ fontFamily: MONO }}
                        label={anomalies.active.length + anomalies.history.length} />}
        />
        <CardContent sx={{ pt: 0 }}>
          <EventList active={anomalies.active} history={anomalies.history} />
          <Typography variant="caption" color="text.secondary" component="p" sx={{ mt: 1.25 }}>
            Poziom zagrożenia (logika rozmyta) ma charakter orientacyjny – wspiera obserwację, nie zastępuje oceny człowieka.
          </Typography>
        </CardContent>
      </Card>
      {/* klucz = sesja: po przełączeniu kamery/sesji zdarzenia sprzed podpięcia nie wywołują powiadomień */}
      <NewEventToast key={session?.id || 'none'} active={anomalies.active} />

      <Card className="lanes-area">
        <CardHeader title="Pasy ruchu" />
        <CardContent>
          <Lanes lanes={lanes} zones={camera.zones} calibrated={!!camera.homography || !!modules.lanes?.calibrated} />
          {modules.lanes?.series && (
            <Suspense fallback={null}>
              <LaneCompare lanes={modules.lanes} laneIds={camera.zones.filter((z) => z.type === 'lane').map((z) => z.id)} />
            </Suspense>
          )}
        </CardContent>
      </Card>
    </Box>
  )
}

function Stat({ icon, label, value, color, alert }) {
  return (
    <Card sx={{ display: 'flex', alignItems: 'center', gap: { xs: 1, sm: 1.5 }, px: { xs: 1.25, sm: 2 }, py: 1.5,
                ...(alert && { borderColor: 'error.main', boxShadow: `0 0 0 1px ${COLORS.red} inset` }) }}>
      <Box sx={{ width: 42, height: 42, borderRadius: '50%', display: 'grid', placeItems: 'center', flex: 'none',
                 color, bgcolor: alpha(color, 0.14) }}>
        {icon}
      </Box>
      <Box sx={{ minWidth: 0 }}>
        <Typography sx={{ fontSize: 26, fontWeight: 600, fontFamily: MONO, lineHeight: 1.15,
                          color: alert ? 'error.main' : 'text.primary' }}>
          {value}
        </Typography>
        {/* bez obcinania – na wąskim ekranie etykieta przechodzi do drugiej linii */}
        <Typography variant="body2" color="text.secondary" sx={{ lineHeight: 1.3 }}>{label}</Typography>
      </Box>
    </Card>
  )
}

// Analiza obrazu → strumień MJPEG z backendu (ramki rysuje serwer).
// Odtwarzanie tracków / brak sesji → klatka referencyjna + nakładka SVG rysowana tutaj.
function MjpegFrame({ session }) {
  // 'loading' → pierwsza klatka jeszcze nie przyszła, 'ok' → obraz leci, 'error' → strumień zerwany
  const [state, setState] = useState('loading')
  // zerwany strumień (np. chwilowy brak sieci) – automatycznie ponawiamy, maks. 5 razy co 3 s
  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    if (state !== 'error' || attempt >= 5) return undefined
    const t = setTimeout(() => { setAttempt((a) => a + 1); setState('loading') }, 3000)
    return () => clearTimeout(t)
  }, [state, attempt])
  return (
    <div className="frame">
      {state === 'loading' && (
        <div className="placeholder">
          <Box sx={{ width: 'min(360px, 80%)' }}>
            Łączenie ze strumieniem… (pierwsza klatka po załadowaniu modelu)
            <LinearProgress color="primary" sx={{ mt: 2 }} />
          </Box>
        </div>
      )}
      {state === 'error' && (
        <div className="placeholder" role="status">
          {attempt < 5 ? 'Utracono podgląd – ponawiam połączenie…' : 'Utracono podgląd – odśwież stronę lub uruchom analizę ponownie.'}
        </div>
      )}
      <img key={attempt} src={`${api.streamUrl(session.id)}${attempt ? `?r=${attempt}` : ''}`} alt="Podgląd analizy"
           style={state === 'ok' ? undefined : { display: 'none' }}
           onLoad={() => setState('ok')} onError={() => setState('error')} />
      <span className="badge live"><span className="rec" />na żywo · YOLO26 + ByteTrack</span>
    </div>
  )
}

function LiveFrame({ camera, live, session }) {
  const [imgErr, setImgErr] = useState(false)
  const isVideo = session && !session.replay && ['running', 'starting'].includes(session.status)
  const frame = live?.last_frame
  const W = frame?.width || 1280
  const H = frame?.height || 720

  if (isVideo) return <MjpegFrame key={session.id} session={session} />

  const tracks = live?.modules?.prediction?.tracks || []
  const flagged = new Set((live?.modules?.anomalies?.active || []).map((e) => e.track_id))
  return (
    <div className="frame">
      {!imgErr ? (
        <img src={api.snapshotUrl(camera.camera_id)} alt="Klatka referencyjna" onError={() => setImgErr(true)} />
      ) : (
        <div className="placeholder">Brak klatki referencyjnej – pobierz ją w Edytorze stref.</div>
      )}
      <Overlay width={W} height={H}>
        <ZoneShapes zones={camera.zones} width={W} height={H} />
        {tracks.map((t) => (
          <g key={t.track_id}>
            <polyline points={t.trajectory.map((p) => p.join(',')).join(' ')} fill="none" stroke={COLORS.cyan} strokeWidth="3" />
            {t.predicted.length > 0 && (
              <line x1={t.trajectory.at(-1)[0]} y1={t.trajectory.at(-1)[1]} x2={t.predicted.at(-1)[0]} y2={t.predicted.at(-1)[1]}
                    stroke="#e879f9" strokeWidth="3" strokeDasharray="6 4" markerEnd="url(#arrow)" />
            )}
          </g>
        ))}
        {(frame?.objects || []).map((o) => {
          const [x1, y1, x2, y2] = o.bbox
          const c = flagged.has(o.track_id) ? COLORS.red : COLORS.green
          return (
            <g key={o.track_id}>
              <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} fill="none" stroke={c} strokeWidth="3" />
              <text x={x1} y={y1 - 6} fill={c} fontSize="16" fontWeight="700" paintOrder="stroke" stroke="#000" strokeWidth="3">
                #{o.track_id} {o.cls}
              </text>
            </g>
          )
        })}
      </Overlay>
      <span className="badge">
        {session?.replay ? 'odtwarzanie tracków na klatce referencyjnej' : 'klatka referencyjna · uruchom analizę'}
      </span>
    </div>
  )
}

// Powiadomienie w aplikacji o każdym nowym aktywnym zdarzeniu (wymaganie 5.1 specyfikacji).
function NewEventToast({ active }) {
  const seen = useRef(null)
  const [toast, setToast] = useState(null)
  useEffect(() => {
    const keys = active.map((e) => `${e.type}-${e.track_id}-${e.ts_start}`)
    if (seen.current === null) { seen.current = new Set(keys); return } // zdarzenia sprzed otwarcia strony bez powiadomienia
    const fresh = active.filter((e, i) => !seen.current.has(keys[i]))
    keys.forEach((k) => seen.current.add(k))
    // eslint-disable-next-line react-hooks/set-state-in-effect
    if (fresh.length) setToast(fresh.at(-1))
  }, [active])
  if (!toast) return null
  const sev = SEVERITY[toast.severity] || { label: '–' }
  const color = toast.severity === 'high' ? 'error' : toast.severity === 'medium' ? 'warning' : 'info'
  return (
    <Snackbar open anchorOrigin={{ vertical: 'bottom', horizontal: 'right' }} autoHideDuration={8000}
              onClose={(_, reason) => reason !== 'clickaway' && setToast(null)}>
      <Alert severity={color} variant="filled" onClose={() => setToast(null)}>
        {EVENT_LABELS[toast.type] || toast.type} · strefa {toast.zone_id} · pojazd #{toast.track_id} · zagrożenie: {sev.label}
      </Alert>
    </Snackbar>
  )
}

function EventList({ active, history }) {
  const items = [
    ...active.map((e) => ({ ...e, _active: true })),
    ...[...history].reverse(),
  ]
  if (!items.length) return <Empty>Brak zdarzeń</Empty>
  return (
    <List dense disablePadding sx={{ display: 'flex', flexDirection: 'column', gap: 0.75, maxHeight: 520, overflow: 'auto' }}>
      {items.map((e, i) => {
        const sev = SEVERITY[e.severity] || { label: '–', color: COLORS.muted }
        return (
          <ListItem key={`${e.type}-${e.track_id}-${e.ts_start}-${i}`} className={e._active ? 'event-active' : undefined}
                    sx={{ bgcolor: COLORS.paper2, borderRadius: 2, borderLeft: `4px solid ${sev.color}`, gap: 1, pr: 1.25 }}>
            {e._active && <WarningAmberIcon fontSize="small" sx={{ color: 'error.main' }} />}
            <ListItemText
              primary={EVENT_LABELS[e.type] || e.type}
              slotProps={{
                primary: { sx: { fontWeight: 600 } },
                secondary: { sx: { fontFamily: MONO, fontSize: 12 } },
              }}
              secondary={
                <>
                  {e.zone_id} · pojazd #{e.track_id} · {fmtTime(e.ts_start)}
                  {e.ts_end != null ? `–${fmtTime(e.ts_end)}` : ' · trwa'}
                  {e.score != null && ` · ${(e.score * 100).toFixed(0)}%`}
                </>
              }
            />
            <Chip size="small" label={sev.label} sx={{ bgcolor: sev.color, color: '#111', height: 22 }} />
          </ListItem>
        )
      })}
    </List>
  )
}

function Empty({ children }) {
  return <Typography color="text.secondary" align="center" sx={{ py: 1.5 }}>{children}</Typography>
}

function Lanes({ lanes, zones, calibrated }) {
  const laneZones = zones.filter((z) => z.type === 'lane')
  if (!laneZones.length) return <Empty>Ta kamera nie ma zdefiniowanych pasów – dodaj je w Edytorze stref.</Empty>
  const byId = Object.fromEntries(lanes.map((l) => [l.lane_id, l]))
  return (
    <Box sx={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fill, minmax(220px, 1fr))', gap: 1.25 }}>
      {laneZones.map((z) => {
        const l = byId[z.id]
        // brak danych pasa (np. przed startem analizy) – szary pasek zamiast mylących "100% płynności"
        const fl = l?.fluidity
        const color = fl == null ? 'inherit' : fl > 0.66 ? 'success' : fl > 0.33 ? 'warning' : 'error'
        return (
          <Box key={z.id} sx={{ bgcolor: COLORS.paper2, borderRadius: 2, px: 1.5, py: 1.25, border: 1, borderColor: 'divider' }}>
            <Box sx={{ display: 'flex', justifyContent: 'space-between', gap: 1 }}>
              <Typography sx={{ fontWeight: 600 }}>{z.id}</Typography>
              <Typography variant="body2" color="text.secondary" sx={{ fontFamily: MONO }}>
                {l ? `${l.total_vehicles} poj.` : ''}
              </Typography>
            </Box>
            <Typography variant="caption" color="text.secondary" component="div" noWrap sx={{ minHeight: 20, mb: 1 }}>
              {z.name}
            </Typography>
            <Box sx={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 0.75, textAlign: 'center' }}>
              <Kv value={l ? l.vehicles : '–'} label="na pasie" />
              {/* z kalibracją kamery: kolejka w metrach i prędkość w km/h (także zanim pojawią się dane) */}
              {calibrated
                ? <Tooltip title={l ? `${l.queue} poj. w kolejce` : ''}>
                    <div><Kv value={l?.queue_m != null ? `${l.queue_m} m` : '–'} label="kolejka" /></div>
                  </Tooltip>
                : <Kv value={l ? l.queue : '–'} label="w kolejce" />}
              {calibrated
                ? <Tooltip title="Średnia prędkość pojazdów na pasie (z kalibracji kamery)">
                    <div><Kv value={l?.avg_speed_kmh ?? '–'} label="km/h" /></div>
                  </Tooltip>
                : <Tooltip title="Prędkość w pikselach obrazu na sekundę – skalibruj kamerę, aby widzieć km/h">
                    <div><Kv value={l?.avg_speed_px_s ?? '–'} label="px/s" /></div>
                  </Tooltip>}
            </Box>
            <Tooltip title={fl == null ? 'Płynność: brak danych' : `Płynność ${Math.round(fl * 100)}%`}>
              <LinearProgress variant="determinate" color={color} value={fl == null ? 0 : Math.max(4, Math.round(fl * 100))}
                              aria-label={`Płynność pasa ${z.id}`} sx={{ mt: 1.25, ...(fl == null && { color: 'text.disabled' }) }} />
            </Tooltip>
          </Box>
        )
      })}
    </Box>
  )
}

function Kv({ value, label }) {
  return (
    <div>
      <Typography sx={{ fontFamily: MONO, fontSize: 18, fontWeight: 600, lineHeight: 1.3 }}>{value}</Typography>
      <Typography variant="caption" color="text.secondary">{label}</Typography>
    </div>
  )
}
