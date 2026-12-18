import 'leaflet/dist/leaflet.css'
import { useEffect } from 'react'
import { CircleMarker, MapContainer, Popup, TileLayer, Tooltip, useMap } from 'react-leaflet'
import { Bar } from 'react-chartjs-2'
import {
  Alert, Box, Card, CardContent, CardHeader, Chip, List, ListItem, ListItemText, Typography,
} from '@mui/material'
import BarChartIcon from '@mui/icons-material/BarChart'
import InfoOutlinedIcon from '@mui/icons-material/InfoOutlined'
import { COLORS, MONO } from '../theme'
import { CLASS } from '../lib/charts'
import HistoryPanel from './HistoryPanel'
import OdMatrix from './OdMatrix'
// minuty od startu analizy: 120 → "2", 90 → "1,5"
const fmtMin = (s) => (Math.round((s / 60) * 10) / 10).toLocaleString('pl-PL')


const LEVEL = {
  low: { label: 'małe natężenie', color: COLORS.green },
  medium: { label: 'średnie natężenie', color: COLORS.amber },
  high: { label: 'duże natężenie', color: COLORS.red },
}
const SELECTED = COLORS.accent
const OTHER = '#64748b'

const CHART_OPTIONS = {
  maintainAspectRatio: false,
  animation: false,
  scales: {
    x: { stacked: true, ticks: { color: COLORS.muted }, grid: { color: COLORS.line },
         title: { display: true, text: 'minuta od startu analizy', color: COLORS.muted } },
    y: { stacked: true, beginAtZero: true, ticks: { color: COLORS.muted, precision: 0 }, grid: { color: COLORS.line },
         title: { display: true, text: 'liczba pojazdów', color: COLORS.muted } },
  },
  plugins: {
    legend: { labels: { color: COLORS.text, usePointStyle: true, pointStyle: 'rectRounded' } },
    tooltip: {
      backgroundColor: '#1f2a37', borderColor: COLORS.line, borderWidth: 1, titleColor: COLORS.text, bodyColor: COLORS.text,
      callbacks: { title: (items) => `${items[0].label} min` },
    },
  },
}

function FlyTo({ camera }) {
  const map = useMap()
  useEffect(() => {
    if (camera?.location) map.flyTo([camera.location.lat, camera.location.lon], 16, { duration: 0.8 })
  }, [camera, map])
  return null
}

function LegendDot({ color, label }) {
  return (
    <Chip size="small" variant="outlined" label={label}
          icon={<Box component="span" sx={{ width: 10, height: 10, borderRadius: '50%', bgcolor: color, ml: '8px !important' }} />}
          sx={{ color: 'text.secondary', fontWeight: 400 }} />
  )
}

export default function GisView({ cameras, camera, live, onSelect }) {
  const gis = live?.modules?.gis
  const activeCam = live?.session?.camera_id
  const located = cameras.filter((c) => c.location)
  const start = camera.location ? [camera.location.lat, camera.location.lon] : [30, 0]

  const series = gis?.series || []
  const classes = Object.keys(CLASS).filter((c) => series.some((b) => b.by_class[c]))
  const chartData = {
    labels: series.map((b) => `${fmtMin(b.t_start)}–${fmtMin(b.t_end)}`),
    datasets: classes.map((c) => ({
      label: CLASS[c].label,
      data: series.map((b) => b.by_class[c] || 0),
      backgroundColor: CLASS[c].color,
      borderRadius: 3,
    })),
  }
  const totals = gis?.total_by_class || {}

  return (
    <Box className="grid-gis">
      <Card>
        <CardHeader title="Mapa kamer" />
        <CardContent>
          <div className="map">
            <MapContainer center={start} zoom={camera.location ? 16 : 2} maxZoom={19} style={{ height: '100%' }} worldCopyJump>
              <TileLayer maxZoom={19}
                attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>'
                url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
              />
              <FlyTo camera={camera} />
              {located.map((c) => {
                const isActive = c.camera_id === activeCam && gis
                const color = isActive ? LEVEL[gis.current_level].color : c.camera_id === camera.camera_id ? SELECTED : OTHER
                return (
                  <CircleMarker key={c.camera_id} center={[c.location.lat, c.location.lon]}
                                radius={isActive ? 14 : 9} pathOptions={{ color, fillColor: color, fillOpacity: 0.6, weight: 2 }}
                                eventHandlers={{ click: () => onSelect(c.camera_id) }}>
                    <Tooltip>{c.name}</Tooltip>
                    <Popup>
                      <b>{c.name}</b><br />
                      {isActive && <>Teraz: {LEVEL[gis.current_level].label} ({gis.current_vehicles} poj. w ostatnich {gis.bin_s} s)
                        {!gis.thresholds_calibrated && ' – progi domyślne, nieskalibrowane dla tej drogi'}<br /></>}
                      <span className="small muted">{c.notes}</span>
                    </Popup>
                  </CircleMarker>
                )
              })}
              {(gis?.positions || []).map((p) => (
                <CircleMarker key={p.track_id} center={[p.lat, p.lon]} radius={4} pathOptions={{ color: COLORS.cyan, fillOpacity: 1 }} />
              ))}
            </MapContainer>
          </div>
          <Box sx={{ display: 'flex', gap: 1, mt: 1.5, flexWrap: 'wrap' }}>
            {Object.values(LEVEL).map((l) => <LegendDot key={l.label} color={l.color} label={l.label} />)}
            <LegendDot color={SELECTED} label="wybrana kamera" />
            <LegendDot color={OTHER} label="pozostałe" />
          </Box>
          {!camera.location && (
            <Alert severity="info" variant="outlined" sx={{ mt: 1.5 }}>Ta kamera nie ma lokalizacji – ustaw ją w Edytorze stref.</Alert>
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader
          title="Bieżąca sesja – pojazdy w czasie"
          action={gis && <Chip size="small" icon={<BarChartIcon />} label={`przedziały ${gis.bin_s} s`} />}
        />
        <CardContent>
          {series.length ? (
            <>
              <div className="chart-box">
                <Bar data={chartData} options={CHART_OPTIONS} />
              </div>
              <Typography variant="overline" component="h2" color="text.secondary" sx={{ display: 'block', mt: 2 }}>
                Podsumowanie
              </Typography>
              <List dense disablePadding>
                <ListItem divider disableGutters>
                  <ListItemText primary="Wszystkie pojazdy (unikalne)" slotProps={{ primary: { sx: { fontWeight: 600 } } }} />
                  <Typography sx={{ fontFamily: MONO, fontWeight: 700, fontSize: 18 }}>{gis.total_vehicles}</Typography>
                </ListItem>
                {Object.entries(totals).map(([k, v]) => (
                  <ListItem key={k} divider disableGutters>
                    <Box component="span" sx={{ width: 10, height: 10, borderRadius: 0.5, mr: 1.25, flex: 'none',
                                                bgcolor: CLASS[k]?.color || COLORS.muted }} />
                    <ListItemText primary={CLASS[k]?.label || k} />
                    <Typography sx={{ fontFamily: MONO }}>{v}</Typography>
                  </ListItem>
                ))}
              </List>
              <Box sx={{ display: 'flex', gap: 1, mt: 1.5, color: 'text.secondary' }}>
                <InfoOutlinedIcon fontSize="small" sx={{ mt: '1px' }} />
                <Typography variant="body2">
                  Statystyki dotyczą tylko obserwowanego miejsca. Mapa nie pokazuje natężenia na odcinkach, których kamera nie widzi.
                </Typography>
              </Box>
            </>
          ) : (
            <Typography color="text.secondary" align="center" sx={{ py: 4 }}>
              Uruchom analizę, aby zobaczyć statystyki{activeCam && activeCam !== camera.camera_id ? ' (trwa analiza innej kamery)' : ''}.
            </Typography>
          )}
        </CardContent>
      </Card>

      {live?.modules?.od && activeCam === camera.camera_id && (
        <Card>
          <CardHeader title="Bieżąca sesja – relacje wlot → wylot"
            subheader="Ile pojazdów pojechało z którego wlotu na który wylot (pełne przejazdy)" />
          <CardContent>
            <OdMatrix od={Object.fromEntries(Object.entries(live.modules.od.matrix).flatMap(([o, r]) =>
                        Object.entries(r).map(([d, n]) => [`${o}>${d}`, n])))}
                      origins={live.modules.od.origins} destinations={live.modules.od.destinations}
                      stitched={live.modules.od.stitched} onlyIn={live.modules.od.only_in} onlyOut={live.modules.od.only_out} />
          </CardContent>
        </Card>
      )}

      <HistoryPanel key={camera.camera_id} camera={camera} liveHere={activeCam === camera.camera_id && live?.session?.status === 'running'} />
    </Box>
  )
}
