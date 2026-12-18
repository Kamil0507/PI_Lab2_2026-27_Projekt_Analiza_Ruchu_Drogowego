import { useMemo, useState } from 'react'
import { Bar } from 'react-chartjs-2'
import { Box, ToggleButton, ToggleButtonGroup, Typography } from '@mui/material'
import { COLORS } from '../theme'
import { axis, fluidityColor, LEGEND, TOOLTIP } from '../lib/charts'

// Porównanie pasów (specyfikacja 5.4) w wybranym oknie czasu: pojazdy, średnia kolejka i płynność.
// Dane: lanes.series z modułu pasów (przedziały 1-minutowe od startu analizy).
const WINDOWS = [
  { v: 5, label: '5 min' },
  { v: 15, label: '15 min' },
  { v: 60, label: '1 h' },
  { v: 0, label: 'cała sesja' },
]

function aggregateLanes(series, laneIds, minutes) {
  return laneIds.map((id) => {
    const bins = series?.[id] || []
    const last = bins.length ? bins[bins.length - 1].t_start : 0
    // ostatnie `minutes` minut, łącznie z bieżącym (niepełnym) przedziałem
    const sel = minutes ? bins.filter((b) => b.t_start > last - minutes * 60) : bins
    const withFlow = sel.filter((b) => b.fluidity != null)
    const avg = (k) => (withFlow.length ? withFlow.reduce((a, b) => a + b[k], 0) / withFlow.length : null)
    return {
      id,
      vehicles: sel.reduce((a, b) => a + b.vehicles, 0),
      queue: avg('queue'),
      fluidity: avg('fluidity'),
    }
  })
}

function chartConfig(rows) {
  const data = {
    labels: rows.map((r) => r.id),
    datasets: [
      {
        type: 'bar', label: 'Pojazdy w oknie', yAxisID: 'y', data: rows.map((r) => r.vehicles),
        backgroundColor: COLORS.blue, borderRadius: 3, order: 2,
      },
      {
        type: 'bar', label: 'Płynność [%]', yAxisID: 'y1', data: rows.map((r) => (r.fluidity == null ? null : Math.round(r.fluidity * 100))),
        backgroundColor: rows.map((r) => fluidityColor(r.fluidity)), borderRadius: 3, order: 1,
      },
    ],
  }
  const options = {
    maintainAspectRatio: false,
    animation: false,
    scales: {
      x: axis(''),
      y: axis('pojazdy', { beginAtZero: true, position: 'left', ticks: { color: COLORS.muted, precision: 0 } }),
      y1: axis('płynność %', { min: 0, max: 100, position: 'right', grid: { drawOnChartArea: false } }),
    },
    plugins: {
      legend: LEGEND,
      tooltip: {
        ...TOOLTIP,
        callbacks: {
          afterBody: (items) => {
            const r = rows[items[0].dataIndex]
            return r.queue == null ? '' : `Średnia kolejka: ${r.queue.toFixed(1)} poj.`
          },
        },
      },
    },
  }
  return { data, options }
}

export default function LaneCompare({ lanes, laneIds }) {
  const [win, setWin] = useState(15)
  // stan sesji przychodzi co 0,5 s, a przedziały minutowe zmieniają się rzadziej – wykres
  // dostaje nowe obiekty tylko przy faktycznej zmianie danych
  const rowsKey = JSON.stringify(aggregateLanes(lanes?.series, laneIds, win))
  const rows = useMemo(() => JSON.parse(rowsKey), [rowsKey])
  const { data, options } = useMemo(() => chartConfig(rows), [rows])
  if (!rows.some((r) => r.vehicles || r.fluidity != null)) return null
  return (
    <Box sx={{ mt: 2 }}>
      <Box sx={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 1, flexWrap: 'wrap', mb: 1 }}>
        <Typography variant="overline" color="text.secondary">Porównanie pasów</Typography>
        <ToggleButtonGroup size="small" exclusive value={win} onChange={(_, v) => v != null && setWin(v)}
                           aria-label="Okno czasu porównania pasów">
          {WINDOWS.map((w) => <ToggleButton key={w.v} value={w.v}>{w.label}</ToggleButton>)}
        </ToggleButtonGroup>
      </Box>
      <div style={{ height: 240 }}><Bar data={data} options={options} /></div>
    </Box>
  )
}
