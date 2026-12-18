// Wspólna konfiguracja Chart.js (kolory motywu) – importowana tylko przez leniwie ładowane widoki.
import {
  BarElement, CategoryScale, Chart as ChartJS, Legend, LinearScale, LineElement, PointElement, Tooltip,
} from 'chart.js'
import { COLORS } from '../theme'

ChartJS.register(CategoryScale, LinearScale, BarElement, LineElement, PointElement, Legend, Tooltip)
ChartJS.defaults.font.family = "Roboto, 'Segoe UI', system-ui, sans-serif"
ChartJS.defaults.color = COLORS.muted

export const CLASS = {
  car: { label: 'Samochody osobowe', color: COLORS.blue },
  truck: { label: 'Ciężarowe', color: COLORS.amber },
  bus: { label: 'Autobusy', color: COLORS.violet },
  motorcycle: { label: 'Motocykle', color: COLORS.green },
}

export const axis = (title, extra = {}) => ({
  ticks: { color: COLORS.muted }, grid: { color: COLORS.line },
  title: { display: !!title, text: title, color: COLORS.muted }, ...extra,
})

export const TOOLTIP = {
  backgroundColor: '#1f2a37', borderColor: COLORS.line, borderWidth: 1, titleColor: COLORS.text, bodyColor: COLORS.text,
}

export const LEGEND = { labels: { color: COLORS.text, usePointStyle: true, pointStyle: 'rectRounded' } }

// kolor płynności pasa: zielony > 66%, bursztyn > 33%, czerwony
export const fluidityColor = (f) => (f == null ? COLORS.muted : f > 0.66 ? COLORS.green : f > 0.33 ? COLORS.amber : COLORS.red)
