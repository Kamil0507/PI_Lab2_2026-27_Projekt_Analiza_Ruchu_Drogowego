import 'leaflet/dist/leaflet.css'
import { useEffect, useMemo, useState } from 'react'
import { CircleMarker, MapContainer, Popup, TileLayer, Tooltip, useMap } from 'react-leaflet'
import { Bar } from 'react-chartjs-2'
import {
  Alert, Box, Card, CardContent, CardHeader, Chip, IconButton, List, ListItem, ListItemText, Tooltip as MuiTooltip, Typography,
} from '@mui/material'
import BarChartIcon from '@mui/icons-material/BarChart'
import DownloadIcon from '@mui/icons-material/Download'
import ZoomInMapIcon from '@mui/icons-material/ZoomInMap'
import InfoOutlinedIcon from '@mui/icons-material/InfoOutlined'
import { COLORS, MONO } from '../theme'
import { CLASS } from '../lib/charts'
import { downloadCsv, fileStamp, odRows } from '../lib/csv'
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
const VEHICLE = COLORS.cyan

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

// przelot tylko przy zmianie położenia (nie przy każdym odświeżeniu listy kamer, które tworzy nowe obiekty)
function FlyTo({ lat, lon }) {
  const map = useMap()
  useEffect(() => {
    if (lat != null && lon != null) map.flyTo([lat, lon], Math.max(map.getZoom(), 16), { duration: 0.8 })
  }, [lat, lon, map])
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

  const series = gis?.series
  // stan sesji przychodzi co 0,5 s, a przedziały zmieniają się rzadko – wykres aktualizujemy tylko przy zmianie danych
  const seriesKey = JSON.stringify(series || [])
  const chartData = useMemo(() => {
    const ser = JSON.parse(seriesKey)
    const classes = Object.keys(CLASS).filter((c) => ser.some((b) => b.by_class[c]))
    return {
      labels: ser.map((b) => `${fmtMin(b.t_start)}–${fmtMin(b.t_end)}`),
      datasets: classes.map((c) => ({
        label: CLASS[c].label,
        data: ser.map((b) => b.by_class[c] || 0),
        backgroundColor: CLASS[c].color,
        borderRadius: 3,
      })),
    }
  }, [seriesKey])
  const totals = gis?.total_by_class || {}
  const positions = gis?.positions || []
  const [map, setMap] = useState(null)
  // pozycje pojazdów są czytelne dopiero z bliska – szybkie przybliżenie do skrzyżowania kamery
  const zoomToCamera = () => {
    if (map && camera.location) map.flyTo([camera.location.lat, camera.location.lon], 19, { duration: 0.8 })
  }
  const od = live?.modules?.od
  const odHere = od && activeCam === camera.camera_id
  const odCounts = odHere
    ? Object.fromEntries(Object.entries(od.matrix).flatMap(([o, r]) => Object.entries(r).map(([d, n]) => [`${o}>${d}`, n])))
    : null
  const exportOd = () => downloadCsv(`relacje_${camera.camera_id}_${fileStamp()}.csv`, [
    { title: `Relacje wlot → wylot – ${camera.name}, bieżąca sesja`, rows: odRows(odCounts, od.origins, od.destinations) },
  ])

  return (
    <Box className="grid-gis">
      <Card>
        <CardHeader title="Mapa kamer"
          action={camera.location && (
            <MuiTooltip title="Przybliż do skrzyżowania wybranej kamery (pozycje pojazdów)">
              <IconButton onClick={zoomToCamera} aria-label="Przybliż do kamery"><ZoomInMapIcon /></IconButton>
            </MuiTooltip>
          )} />
        <CardContent>
          <div className="map">
            <MapContainer center={start} zoom={camera.location ? 16 : 2} maxZoom={19} style={{ height: '100%' }} worldCopyJump ref={setMap}>
              <TileLayer maxZoom={19}
                attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>'
                url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
              />
              <FlyTo lat={camera.location?.lat} lon={camera.location?.lon} />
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
              {positions.map((p) => (
                <CircleMarker key={p.track_id} center={[p.lat, p.lon]} radius={4} pathOptions={{ color: VEHICLE, fillOpacity: 1 }}>
                  <Tooltip>pojazd #{p.track_id}{p.cls ? ` · ${CLASS[p.cls]?.label || p.cls}` : ''}</Tooltip>
                </CircleMarker>
              ))}
            </MapContainer>
          </div>
          <Box sx={{ display: 'flex', gap: 1, mt: 1.5, flexWrap: 'wrap' }}>
            {Object.values(LEVEL).map((l) => <LegendDot key={l.label} color={l.color} label={l.label} />)}
            <LegendDot color={SELECTED} label="wybrana kamera" />
            <LegendDot color={OTHER} label="pozostałe" />
            {positions.length > 0 && <LegendDot color={VEHICLE} label={`pojazdy (${positions.length})`} />}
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
          {series?.length ? (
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

      {odHere && (
        <Card>
          <CardHeader title="Bieżąca sesja – relacje wlot → wylot"
            subheader="Ile pojazdów pojechało z którego wlotu na który wylot (pełne przejazdy)"
            action={
              <MuiTooltip title="Pobierz macierz jako CSV">
                <IconButton onClick={exportOd} aria-label="Pobierz macierz relacji jako CSV"><DownloadIcon /></IconButton>
              </MuiTooltip>
            } />
          <CardContent>
            <OdMatrix od={odCounts} origins={od.origins} destinations={od.destinations}
                      stitched={od.stitched} onlyIn={od.only_in} onlyOut={od.only_out} />
          </CardContent>
        </Card>
      )}

      <HistoryPanel key={camera.camera_id} camera={camera} liveHere={activeCam === camera.camera_id && live?.session?.status === 'running'} />
    </Box>
  )
}
