// Eksport tabel do CSV zgodnego z polskim Excelem: separator ";", przecinek dziesiętny, BOM UTF-8.

const cell = (v) => {
  if (v == null) return ''
  const s = typeof v === 'number' ? String(v).replace('.', ',') : String(v)
  return /[";\n\r]/.test(s) ? `"${s.replaceAll('"', '""')}"` : s
}

export function toCsv(rows) {
  return rows.map((r) => r.map(cell).join(';')).join('\r\n')
}

// sekcje: [{ title, rows: [[nagłówki], [wartości]…] }] – w jednym pliku, oddzielone pustym wierszem
export function downloadCsv(filename, sections) {
  const text = sections
    .filter((s) => s.rows.length > 1)
    .map((s) => (s.title ? `${cell(s.title)}\r\n` : '') + toCsv(s.rows))
    .join('\r\n\r\n')
  const blob = new Blob(['\ufeff', text], { type: 'text/csv;charset=utf-8' })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  document.body.appendChild(a)
  a.click()
  a.remove()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

// macierz OD {"A>B": n} → wiersze tabeli (wloty × wyloty) z sumami
export function odRows(od, origins, destinations) {
  const n = (o, d) => od[`${o}>${d}`] || 0
  return [
    ['wlot \\ wylot', ...destinations, 'razem'],
    ...origins.map((o) => [o, ...destinations.map((d) => n(o, d)), destinations.reduce((s, d) => s + n(o, d), 0)]),
    ['razem', ...destinations.map((d) => origins.reduce((s, o) => s + n(o, d), 0)),
      origins.reduce((s, o) => s + destinations.reduce((t, d) => t + n(o, d), 0), 0)],
  ]
}

// znacznik czasu do nazwy pliku: 2026-12-18_2315
export const fileStamp = (d = new Date()) => {
  const p = (x) => String(x).padStart(2, '0')
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}_${p(d.getHours())}${p(d.getMinutes())}`
}
