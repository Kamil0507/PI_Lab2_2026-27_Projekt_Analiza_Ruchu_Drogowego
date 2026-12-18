import { memo, useCallback, useEffect, useRef, useState } from 'react'
import { Bar } from 'react-chartjs-2'
import {
  Alert, Box, Card, CardContent, CardHeader, Checkbox, FormControlLabel, IconButton, LinearProgress, MenuItem, Stack, Table,
  TableBody, TableCell, TableContainer, TableHead, TableRow, TextField, Tooltip, Typography,
} from '@mui/material'
import DownloadIcon from '@mui/icons-material/Download'
import RefreshIcon from '@mui/icons-material/Refresh'
import { api } from '../api'
import { COLORS, MONO } from '../theme'
import { axis, CLASS, fluidityColor, LEGEND, TOOLTIP } from '../lib/charts'
import { downloadCsv, fileStamp, odRows } from '../lib/csv'
import { odLanes } from '../lib/od'
import OdMatrix from './OdMatrix'

// Historia natężenia ze wszystkich zapisanych sesji kamery (specyfikacja 5.3: wybrane przedziały czasu,
// zgromadzone wyniki). Dane: GET /api/cameras/{id}/history, pliki data/stats/.
const RANGES = [
  { v: 1, label: 'Ostatnia godzina' },
  { v: 6, label: 'Ostatnie 6 h' },
  { v: 24, label: 'Ostatnia doba' },
  { v: 24 * 7, label: 'Ostatnie 7 dni' },
  { v: 24 * 30, label: 'Ostatnie 30 dni' },
  { v: 'custom', label: 'Własny zakres…' },
]
const BINS = [
  { v: 60, label: '1 min' },
  { v: 300, label: '5 min' },
  { v: 900, label: '15 min' },
  { v: 3600, label: '1 godzina' },
  { v: 86400, label: '1 doba' },
]
// domyślny przedział dobrany do zakresu, żeby wykres miał rozsądną liczbę słupków
const DEFAULT_BIN = { 1: 60, 6: 300, 24: 900, 168: 3600, 720: 86400 }

const pad = (n) => String(n).padStart(2, '0')
const toLocalInput = (d) => `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}T${pad(d.getHours())}:${pad(d.getMinutes())}`
const fmtStamp = (t, bin) => {
  const d = new Date(t * 1000)
  const day = `${pad(d.getDate())}.${pad(d.getMonth() + 1)}`
  if (bin >= 86400) return day
  const hm = `${pad(d.getHours())}:${pad(d.getMinutes())}`
  return bin >= 3600 ? `${day} ${hm}` : hm
}

// memo: panel nie zależy od stanu sesji przesyłanego co 0,5 s – bez tego wykres przerysowywałby się przy każdej aktualizacji
export default memo(function HistoryPanel({ camera, liveHere }) {
  const [range, setRange] = useState(24)
  const [bin, setBin] = useState(900)
  const [custom, setCustom] = useState(() => {
    const to = new Date()
    return { from: toLocalInput(new Date(to - 24 * 3600e3)), to: toLocalInput(to) }
  })
  const [withRecordings, setWithRecordings] = useState(false)
  const [data, setData] = useState(null)
  const [error, setError] = useState(null)
  const [loading, setLoading] = useState(false)
  const reqId = useRef(0)
  // błędny zakres wyliczany w renderze – bez zapytania do serwera
  const rangeError = range === 'custom' && !(new Date(custom.from) < new Date(custom.to))
    ? 'Początek zakresu musi być przed końcem' : null

  const load = useCallback(() => {
    const params = { bin_s: bin, kinds: withRecordings ? 'live,video,replay' : 'live' }
    if (range === 'custom') {
      params.from = new Date(custom.from).getTime() / 1000
      params.to = new Date(custom.to).getTime() / 1000
      if (!(params.from < params.to)) return
    } else {
      params.hours = range
    }
    // przy szybkiej zmianie zakresu starsza odpowiedź nie może nadpisać nowszej
    const id = ++reqId.current
    setLoading(true)
    api.history(camera.camera_id, params)
      .then((d) => { if (id === reqId.current) { setData(d); setError(null) } })
      .catch((e) => { if (id === reqId.current) setError(`Nie udało się pobrać historii: ${e.message}`) })
      .finally(() => { if (id === reqId.current) setLoading(false) })
  }, [camera.camera_id, range, bin, custom, withRecordings])

  useEffect(() => {
    load() // oxlint-disable-line react/set-state-in-effect -- pobranie danych z serwera
    if (!liveHere || range === 'custom') return undefined
    const t = setInterval(load, 30000) // trwa analiza tej kamery – dociągamy nowe przedziały
    return () => clearInterval(t)
  }, [load, liveHere, range])

  const series = data?.series || []
  const classes = Object.keys(CLASS).filter((c) => series.some((b) => b.by_class[c]))
  const chartData = {
    labels: series.map((b) => fmtStamp(b.t, data.bin_s)),
    datasets: classes.map((c) => ({
      label: CLASS[c].label, data: series.map((b) => b.by_class[c] || 0), backgroundColor: CLASS[c].color, borderRadius: 3,
    })),
  }
  const options = {
    maintainAspectRatio: false,
    animation: false,
    scales: {
      x: axis(`czas (przedziały ${BINS.find((b) => b.v === data?.bin_s)?.label || ''})`, { stacked: true }),
      y: axis('liczba pojazdów', { stacked: true, beginAtZero: true, ticks: { color: COLORS.muted, precision: 0 } }),
    },
    plugins: { legend: LEGEND, tooltip: TOOLTIP },
  }
  const sum = data?.summary

  const exportCsv = () => {
    const { origins, destinations } = odLanes(camera)
    // RRRR-MM-DD GG:MM – Excel rozpoznaje to jako datę
    const stamp = (t) => toLocalInput(new Date(t * 1000)).replace('T', ' ')
    downloadCsv(`historia_${camera.camera_id}_${fileStamp()}.csv`, [
      { title: `Historia natężenia – ${camera.name} (${stamp(data.from)} – ${stamp(data.to)}, przedział ${data.bin_s} s)`, rows: [
        ['początek przedziału', 'pojazdy', ...classes.map((c) => CLASS[c].label), 'czas obserwacji [s]'],
        ...series.map((b) => [stamp(b.t), b.vehicles, ...classes.map((c) => b.by_class[c] || 0), b.observed_s]),
      ] },
      { title: 'Podsumowanie', rows: [
        ['miara', 'wartość'],
        ['pojazdy w zakresie', sum.vehicles],
        ['średnio na godzinę obserwacji', sum.per_hour],
        ['szczyt (pojazdy)', sum.peak?.vehicles],
        ['szczyt (przedział)', sum.peak ? stamp(sum.peak.t) : null],
        ['czas obserwacji [min]', sum.observed_min],
        ['sesje analizy', sum.sessions],
      ] },
      { title: 'Pasy ruchu', rows: [
        ['pas', 'pojazdy', 'średnia kolejka [poj.]', 'płynność [%]'],
        ...data.lanes.map((l) => [l.lane_id, l.vehicles, l.queue, l.fluidity == null ? null : Math.round(l.fluidity * 100)]),
      ] },
      { title: 'Relacje wlot → wylot', rows: data.od && Object.keys(data.od).length ? odRows(data.od, origins, destinations) : [] },
    ])
  }

  return (
    <Card sx={{ gridColumn: '1 / -1' }}>
      <CardHeader
        title="Historia natężenia"
        subheader="Zgromadzone wyniki wszystkich sesji tej kamery – zostają po restarcie serwera"
        action={
          <>
            <Tooltip title="Pobierz CSV (przedziały, podsumowanie, pasy, relacje)">
              <span>
                <IconButton onClick={exportCsv} disabled={!series.length} aria-label="Pobierz historię jako CSV">
                  <DownloadIcon />
                </IconButton>
              </span>
            </Tooltip>
            <Tooltip title="Odśwież">
              <IconButton onClick={load} aria-label="Odśwież historię"><RefreshIcon /></IconButton>
            </Tooltip>
          </>
        }
      />
      <Box sx={{ height: 4 }}>{loading && <LinearProgress aria-label="Ładowanie historii" />}</Box>
      <CardContent>
        <Stack direction="row" spacing={1.5} useFlexGap sx={{ flexWrap: 'wrap', mb: 2, alignItems: 'center' }}>
          <TextField select size="small" label="Zakres" value={range} sx={{ minWidth: 180 }}
                     onChange={(e) => {
                       const v = e.target.value
                       setRange(v)
                       if (DEFAULT_BIN[v]) setBin(DEFAULT_BIN[v])
                     }}>
            {RANGES.map((r) => <MenuItem key={r.v} value={r.v}>{r.label}</MenuItem>)}
          </TextField>
          {range === 'custom' && (
            <>
              <TextField size="small" type="datetime-local" label="Od" value={custom.from}
                         onChange={(e) => setCustom((c) => ({ ...c, from: e.target.value }))} slotProps={{ inputLabel: { shrink: true } }} />
              <TextField size="small" type="datetime-local" label="Do" value={custom.to}
                         onChange={(e) => setCustom((c) => ({ ...c, to: e.target.value }))} slotProps={{ inputLabel: { shrink: true } }} />
            </>
          )}
          <TextField select size="small" label="Przedział" value={bin} onChange={(e) => setBin(e.target.value)} sx={{ minWidth: 130 }}>
            {BINS.map((b) => <MenuItem key={b.v} value={b.v}>{b.label}</MenuItem>)}
          </TextField>
          <Tooltip title="Nagrania i tracki mają czas analizy, nie czas rzeczywisty obserwacji">
            <FormControlLabel control={<Checkbox size="small" checked={withRecordings} onChange={(e) => setWithRecordings(e.target.checked)} />}
                              label="także nagrania i tracki" />
          </Tooltip>
        </Stack>

        {(rangeError || error) && <Alert severity="error" variant="outlined" sx={{ mb: 2 }}>{rangeError || error}</Alert>}
        {sum?.excluded?.length > 0 && (
          <Alert severity="info" variant="outlined" sx={{ mb: 2 }}>
            Pominięto {sum.excluded.length} {sum.excluded.length === 1 ? 'sesję' : 'sesje'} o niepełnych danych:{' '}
            {sum.excluded.map((e) => `${fmtStamp(e.started, 60)} – ${e.reason}`).join('; ')}
          </Alert>
        )}

        {!series.length ? (
          <Typography color="text.secondary" align="center" sx={{ py: 4 }}>
            {!data && !error ? 'Ładowanie historii…'
              : 'Brak zapisanych wyników w tym zakresie. Statystyki zapisują się automatycznie podczas analizy (co 30 s).'}
          </Typography>
        ) : (
          <Box sx={{ display: 'grid', gap: 2, gridTemplateColumns: { xs: '1fr', md: 'minmax(0, 2fr) minmax(0, 1fr)' } }}>
            <div className="chart-box"><Bar data={chartData} options={options} /></div>
            <Box>
              <Table size="small">
                <TableBody>
                  <Row k="Pojazdy w zakresie" v={sum.vehicles} strong />
                  <Row k="Średnio na godzinę obserwacji" v={sum.per_hour ?? '–'} />
                  <Row k="Szczyt" v={sum.peak ? `${sum.peak.vehicles} (${fmtStamp(sum.peak.t, data.bin_s)})` : '–'} />
                  <Row k="Czas obserwacji" v={`${sum.observed_min} min`} />
                  <Row k="Sesje analizy" v={sum.sessions} />
                  {Object.entries(sum.by_class).map(([c, n]) => <Row key={c} k={CLASS[c]?.label || c} v={n} />)}
                </TableBody>
              </Table>
            </Box>
            <TableContainer sx={{ maxHeight: 260 }}>
              <Table size="small" stickyHeader>
                <TableHead>
                  <TableRow>
                    <TableCell>Przedział</TableCell>
                    <TableCell align="right">Razem</TableCell>
                    {classes.map((c) => <TableCell key={c} align="right">{CLASS[c].label}</TableCell>)}
                  </TableRow>
                </TableHead>
                <TableBody>
                  {[...series].reverse().map((b) => (
                    <TableRow key={b.t} hover>
                      <TableCell sx={{ fontFamily: MONO }}>{fmtStamp(b.t, Math.min(data.bin_s, 3600))}</TableCell>
                      <TableCell align="right" sx={{ fontFamily: MONO, fontWeight: 600 }}>{b.vehicles}</TableCell>
                      {classes.map((c) => <TableCell key={c} align="right" sx={{ fontFamily: MONO }}>{b.by_class[c] || 0}</TableCell>)}
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </TableContainer>
            {data.lanes.length > 0 && (
              <TableContainer>
                <Table size="small">
                  <TableHead>
                    <TableRow>
                      <TableCell>Pas</TableCell>
                      <TableCell align="right">Pojazdy</TableCell>
                      <TableCell align="right">Śr. kolejka</TableCell>
                      <TableCell align="right">Płynność</TableCell>
                    </TableRow>
                  </TableHead>
                  <TableBody>
                    {data.lanes.map((l) => (
                      <TableRow key={l.lane_id}>
                        <TableCell sx={{ fontWeight: 600 }}>{l.lane_id}</TableCell>
                        <TableCell align="right" sx={{ fontFamily: MONO }}>{l.vehicles}</TableCell>
                        <TableCell align="right" sx={{ fontFamily: MONO }}>{l.queue ?? '–'}</TableCell>
                        <TableCell align="right" sx={{ fontFamily: MONO, color: fluidityColor(l.fluidity) }}>
                          {l.fluidity == null ? '–' : `${Math.round(l.fluidity * 100)}%`}
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </TableContainer>
            )}
            {data.od && Object.keys(data.od).length > 0 && (
              <Box sx={{ gridColumn: '1 / -1' }}>
                <Typography variant="overline" component="h3" color="text.secondary">Relacje wlot → wylot w zakresie</Typography>
                <OdMatrix od={data.od} {...odLanes(camera)} />
              </Box>
            )}
          </Box>
        )}
      </CardContent>
    </Card>
  )
})

function Row({ k, v, strong }) {
  return (
    <TableRow>
      <TableCell sx={{ color: 'text.secondary', pl: 0 }}>{k}</TableCell>
      <TableCell align="right" sx={{ fontFamily: MONO, fontWeight: strong ? 700 : 400, fontSize: strong ? 18 : undefined, pr: 0 }}>{v}</TableCell>
    </TableRow>
  )
}
