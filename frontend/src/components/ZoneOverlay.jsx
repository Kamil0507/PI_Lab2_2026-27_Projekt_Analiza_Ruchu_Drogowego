import { ZONE_TYPES } from '../api'

// Warstwa SVG na obrazie. viewBox = rozdzielczość obrazu, a domyślne
// preserveAspectRatio (xMidYMid meet) pokrywa się z object-fit: contain obrazka,
// więc współrzędne pikseli trafiają dokładnie w obraz.
export function Overlay({ width, height, children, className = 'zones', ...rest }) {
  return (
    <svg className={className} viewBox={`0 0 ${width} ${height}`} {...rest}>
      <defs>
        <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
          <path d="M0,0 L10,5 L0,10 z" fill="context-stroke" />
        </marker>
      </defs>
      {children}
    </svg>
  )
}

export function centroid(pts) {
  const n = pts.length || 1
  return [pts.reduce((s, p) => s + p[0], 0) / n, pts.reduce((s, p) => s + p[1], 0) / n]
}

export function arrowFrom(zone, w, h, len = 55) {
  if (!zone.direction) return null
  const [cx, cy] = centroid(zone.polygon)
  const [dx, dy] = zone.direction
  const n = Math.hypot(dx, dy) || 1
  const x = cx * w
  const y = cy * h + 16
  return { x1: x, y1: y, x2: x + (len * dx) / n, y2: y + (len * dy) / n }
}

// Rysowanie stref w układzie pikseli (polygon w 0..1).
export function ZoneShapes({ zones, width, height, selectedId, onSelect, labels = true }) {
  return zones.map((z) => {
    const color = ZONE_TYPES[z.type]?.color || '#fff'
    const pts = z.polygon.map(([x, y]) => `${x * width},${y * height}`).join(' ')
    const [cx, cy] = centroid(z.polygon)
    const arrow = arrowFrom(z, width, height)
    const sel = z.id === selectedId
    return (
      <g key={z.id} onPointerDown={onSelect ? (e) => { e.stopPropagation(); onSelect(z.id) } : undefined}
         style={onSelect ? { cursor: 'pointer' } : undefined}>
        <polygon points={pts} fill={color} fillOpacity={sel ? 0.3 : 0.14}
                 stroke={sel ? '#fff' : color} strokeWidth={sel ? 3 : 2} strokeLinejoin="round" />
        {arrow && (
          <line {...arrow} stroke="#fff" strokeWidth="4" markerEnd="url(#arrow)" />
        )}
        {labels && (
          <text x={cx * width} y={cy * height} fill="#fff" fontSize="18" fontWeight="700" textAnchor="middle"
                paintOrder="stroke" stroke="#000" strokeWidth="4">{z.id}</text>
        )}
      </g>
    )
  })
}
