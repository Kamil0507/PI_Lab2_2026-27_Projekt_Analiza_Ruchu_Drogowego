import { useCallback, useEffect, useRef, useState } from 'react'
import {
  Alert, Box, Button, Card, CardContent, CardHeader, Chip, Divider, List, ListItemButton, ListItemIcon, ListItemText,
  MenuItem, TextField, ToggleButton, ToggleButtonGroup, Tooltip, Typography,
} from '@mui/material'
import AddLocationAltIcon from '@mui/icons-material/AddLocationAlt'
import CheckIcon from '@mui/icons-material/Check'
import DeleteOutlineIcon from '@mui/icons-material/DeleteOutlined'
import EditIcon from '@mui/icons-material/Edit'
import InfoOutlinedIcon from '@mui/icons-material/InfoOutlined'
import NavigationIcon from '@mui/icons-material/Navigation'
import NorthEastIcon from '@mui/icons-material/NorthEast'
import PhotoCameraIcon from '@mui/icons-material/PhotoCamera'
import SaveIcon from '@mui/icons-material/Save'
import UndoIcon from '@mui/icons-material/Undo'
import { api, ZONE_TYPES } from '../api'
import { COLORS, MONO } from '../theme'
import { Overlay, ZoneShapes } from './ZoneOverlay'

const r4 = (v) => Math.round(v * 10000) / 10000
const clamp01 = (v) => Math.min(1, Math.max(0, v))

const MODES = {
  select: 'Wskaż strefę, przeciągaj wierzchołki. Kliknij mały punkt na krawędzi, aby dodać wierzchołek; Shift+klik usuwa wierzchołek.',
  draw: 'Klikaj kolejne wierzchołki. Enter lub podwójne kliknięcie kończy (min. 3 punkty), Esc anuluje.',
  direction: 'Przeciągnij strzałkę w kierunku, w którym pojazdy powinny jechać w tej strefie.',
}

// skróty klawiszowe edytora nie mogą działać, gdy fokus jest w polu formularza lub na kontrolce
// (MUI Select / ListItemButton / menu to elementy div z rolą ARIA, a nie natywne <select>/<button>)
const isFormTarget = (t) =>
  ['INPUT', 'SELECT', 'TEXTAREA', 'BUTTON'].includes(t.tagName) || t.isContentEditable ||
  !!t.closest?.('[role="combobox"],[role="listbox"],[role="option"],[role="menu"],[role="menuitem"],[role="button"]')

export default function ZoneEditor({ camera, onSaved, onError, onDirty }) {
  const [cfg, setCfg] = useState(() => structuredClone(camera))
  const [dirty, setDirty] = useState(false)
  const [selected, setSelected] = useState(null)
  const [mode, setMode] = useState('select')
  const [draft, setDraft] = useState([])
  const [arrow, setArrow] = useState(null)
  const [size, setSize] = useState({ w: 1280, h: 720 })
  const [snapV, setSnapV] = useState(() => Date.now())
  const [imgErr, setImgErr] = useState(false)
  const [busy, setBusy] = useState(false)
  const svgRef = useRef(null)
  const dragRef = useRef(null)

  const zone = cfg.zones.find((z) => z.id === selected)

  const update = useCallback((fn) => {
    setCfg((c) => { const n = structuredClone(c); fn(n); return n })
    setDirty(true)
  }, [])
  const updateZone = (id, fn) => update((c) => { const z = c.zones.find((x) => x.id === id); if (z) fn(z) })

  // piksele ekranu -> współrzędne 0..1 obrazu
  const toNorm = (e) => {
    const svg = svgRef.current
    const pt = svg.createSVGPoint()
    pt.x = e.clientX
    pt.y = e.clientY
    const p = pt.matrixTransform(svg.getScreenCTM().inverse())
    return [clamp01(p.x / size.w), clamp01(p.y / size.h)]
  }

  const removeZone = (id) => {
    update((c) => { c.zones = c.zones.filter((z) => z.id !== id) })
    setSelected(null)
  }

  const finishDraft = useCallback(() => {
    if (draft.length < 3) return
    let n = cfg.zones.length + 1
    while (cfg.zones.some((z) => z.id === `Z${n}`)) n++
    const id = `Z${n}`
    update((c) => c.zones.push({ id, type: 'lane', name: '', polygon: draft.map(([x, y]) => [r4(x), r4(y)]), direction: null }))
    setDraft([])
    setSelected(id)
    setMode('select')
  }, [draft, cfg.zones, update])

  useEffect(() => {
    const onKey = (e) => {
      if (isFormTarget(e.target)) return
      if (e.key === 'Escape') { setDraft([]); setArrow(null); setMode('select') }
      if (e.key === 'Enter' && mode === 'draw') finishDraft()
      if ((e.key === 'Delete') && zone && mode === 'select') removeZone(zone.id)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  })

  // App pyta o potwierdzenie przy zmianie zakładki/kamery, gdy są niezapisane zmiany
  useEffect(() => {
    onDirty?.(dirty)
    return () => onDirty?.(false)
  }, [dirty, onDirty])

  // ostrzeżenie przy zamykaniu karty z niezapisanymi zmianami
  useEffect(() => {
    if (!dirty) return
    const h = (e) => { e.preventDefault() }
    window.addEventListener('beforeunload', h)
    return () => window.removeEventListener('beforeunload', h)
  }, [dirty])

  const onDown = (e) => {
    if (e.button !== 0) return
    if (mode === 'draw') {
      // drugi klik dwukliku (kończy rysowanie) nie dodaje zdublowanego wierzchołka
      if (e.detail > 1) return
      setDraft((d) => [...d, toNorm(e)])
    } else if (mode === 'direction' && zone) {
      const p = toNorm(e)
      setArrow({ from: p, to: p })
      svgRef.current.setPointerCapture(e.pointerId)
    } else if (mode === 'select') {
      setSelected(null)
    }
  }

  const onMove = (e) => {
    if (dragRef.current) {
      const { zid, idx } = dragRef.current
      const [x, y] = toNorm(e)
      updateZone(zid, (z) => { z.polygon[idx] = [r4(x), r4(y)] })
    } else if (arrow) {
      setArrow((a) => ({ ...a, to: toNorm(e) }))
    }
  }

  const onUp = () => {
    dragRef.current = null
    if (arrow && zone) {
      const dx = (arrow.to[0] - arrow.from[0]) * size.w
      const dy = (arrow.to[1] - arrow.from[1]) * size.h
      const n = Math.hypot(dx, dy)
      if (n > 10) updateZone(zone.id, (z) => { z.direction = [r4(dx / n), r4(dy / n)] })
      setArrow(null)
      setMode('select')
    }
  }

  const renameZone = (input) => {
    const id = input.value.trim().replace(/\s+/g, '_')
    if (id === zone.id) return
    let problem = null
    if (!/^[A-Za-z0-9_-]{1,64}$/.test(id)) problem = 'Identyfikator: tylko litery, cyfry, _ i - (bez polskich znaków).'
    else if (cfg.zones.some((z) => z.id === id)) problem = `Strefa „${id}” już istnieje.`
    if (problem) {
      onError(problem)
      input.value = zone.id
      return
    }
    updateZone(zone.id, (z) => { z.id = id })
    setSelected(id)
  }

  // puste pole = brak lokalizacji (wcześniej Number('') dawało 0, czyli punkt 0,0 na Atlantyku)
  const setCoord = (key, raw) => update((c) => {
    const loc = { lat: c.location?.lat ?? '', lon: c.location?.lon ?? '', [key]: raw === '' ? '' : Number(raw) }
    c.location = loc.lat === '' && loc.lon === '' ? null : loc
  })

  const save = async () => {
    const l = cfg.location
    if (l && (l.lat === '' || l.lon === '')) {
      onError('Uzupełnij obie współrzędne kamery albo wyczyść obie.')
      return
    }
    setBusy(true)
    try {
      const saved = await api.saveCamera(cfg)
      setCfg(saved)
      setDirty(false)
      onSaved?.()
    } catch (e) {
      onError(`Zapis nie powiódł się: ${e.message}`)
    } finally {
      setBusy(false)
    }
  }

  const refreshSnapshot = async () => {
    setBusy(true)
    try {
      await api.refreshSnapshot(cfg.camera_id)
      setImgErr(false)
      setSnapV(Date.now())
    } catch (e) {
      onError(`Nie udało się pobrać klatki: ${e.message}`)
    } finally {
      setBusy(false)
    }
  }

  const { w: W, h: H } = size
  const loc = cfg.location || { lat: '', lon: '' }

  return (
    <Box className="grid-editor">
      <Card>
        <CardContent sx={{ pt: 2 }}>
          <Box sx={{ display: 'flex', gap: 1, flexWrap: 'wrap', mb: 1.5, alignItems: 'center' }}>
            <ToggleButtonGroup size="small" value={mode} exclusive aria-label="Tryb edycji">
              <ToggleButton value="select" onClick={() => { setMode('select'); setDraft([]) }}>
                <EditIcon fontSize="small" sx={{ mr: 0.75 }} />Zaznacz / edytuj
              </ToggleButton>
              <ToggleButton value="draw" onClick={() => { setMode('draw'); setDraft([]); setSelected(null) }}>
                <AddLocationAltIcon fontSize="small" sx={{ mr: 0.75 }} />Nowa strefa
              </ToggleButton>
              <ToggleButton value="direction" disabled={!zone || zone.type === 'ignore'} onClick={() => setMode('direction')}>
                <NorthEastIcon fontSize="small" sx={{ mr: 0.75 }} />Kierunek
              </ToggleButton>
            </ToggleButtonGroup>
            {mode === 'draw' && (
              <Button variant="contained" size="small" startIcon={<CheckIcon />} disabled={draft.length < 3} onClick={finishDraft}>
                Zakończ ({draft.length} pkt)
              </Button>
            )}
            <Box sx={{ flex: 1 }} />
            <Button variant="outlined" size="small" color="inherit" startIcon={<PhotoCameraIcon />}
                    onClick={refreshSnapshot} disabled={busy || !cfg.source}>
              Nowa klatka ze źródła
            </Button>
          </Box>
          <div className={`frame editor-frame mode-${mode}`}>
            {!imgErr ? (
              <img src={api.snapshotUrl(cfg.camera_id, snapV)} alt="Klatka referencyjna"
                   onLoad={(e) => setSize({ w: e.target.naturalWidth, h: e.target.naturalHeight })}
                   onError={() => setImgErr(true)} />
            ) : (
              <div className="placeholder">Brak klatki referencyjnej – kliknij „Nowa klatka ze źródła”.</div>
            )}
            <Overlay width={W} height={H} ref={svgRef}
                     onPointerDown={onDown} onPointerMove={onMove} onPointerUp={onUp} onPointerLeave={onUp}
                     onDoubleClick={() => mode === 'draw' && finishDraft()}>
              <ZoneShapes zones={cfg.zones} width={W} height={H} selectedId={selected}
                          onSelect={mode === 'select' ? setSelected : undefined} />
              {zone && mode === 'select' && (
                <g>
                  {zone.polygon.map((p, i) => {
                    const q = zone.polygon[(i + 1) % zone.polygon.length]
                    return (
                      <circle key={`m${i}`} cx={((p[0] + q[0]) / 2) * W} cy={((p[1] + q[1]) / 2) * H} r="6"
                              fill={COLORS.accent} fillOpacity="0.6" style={{ cursor: 'copy' }}
                              onPointerDown={(e) => {
                                e.stopPropagation()
                                updateZone(zone.id, (z) => z.polygon.splice(i + 1, 0, [r4((p[0] + q[0]) / 2), r4((p[1] + q[1]) / 2)]))
                              }} />
                    )
                  })}
                  {zone.polygon.map(([x, y], i) => (
                    <circle key={i} cx={x * W} cy={y * H} r="8" fill="#fff" stroke={COLORS.accent} strokeWidth="3"
                            style={{ cursor: 'grab' }}
                            onPointerDown={(e) => {
                              e.stopPropagation()
                              if (e.shiftKey) {
                                if (zone.polygon.length > 3) updateZone(zone.id, (z) => z.polygon.splice(i, 1))
                                return
                              }
                              svgRef.current.setPointerCapture(e.pointerId)
                              dragRef.current = { zid: zone.id, idx: i }
                            }} />
                  ))}
                </g>
              )}
              {draft.length > 0 && (
                <g>
                  <polyline points={draft.map(([x, y]) => `${x * W},${y * H}`).join(' ')} fill={COLORS.accent} fillOpacity="0.15"
                            stroke={COLORS.accent} strokeWidth="3" strokeDasharray="8 5" />
                  {draft.map(([x, y], i) => <circle key={i} cx={x * W} cy={y * H} r="6" fill={COLORS.accent} />)}
                </g>
              )}
              {arrow && (
                <line x1={arrow.from[0] * W} y1={arrow.from[1] * H} x2={arrow.to[0] * W} y2={arrow.to[1] * H}
                      stroke={COLORS.accent} strokeWidth="5" markerEnd="url(#arrow)" />
              )}
            </Overlay>
          </div>
          <Box sx={{ display: 'flex', gap: 1, mt: 1.25, color: 'text.secondary' }}>
            <InfoOutlinedIcon fontSize="small" sx={{ mt: '1px' }} />
            <Typography variant="body2">{MODES[mode]}</Typography>
          </Box>
        </CardContent>
      </Card>

      <Card component="aside">
        <CardHeader
          title={<>Strefy <Box component="span" sx={{ fontFamily: MONO, color: 'text.primary', ml: 0.5 }}>{cfg.zones.length}</Box></>}
          action={dirty && <Chip size="small" color="warning" variant="outlined" label="niezapisane zmiany" />}
        />
        <CardContent sx={{ display: 'flex', flexDirection: 'column', gap: 1.5 }}>
          <List dense disablePadding sx={{ maxHeight: 260, overflow: 'auto', display: 'flex', flexDirection: 'column', gap: 0.5 }}>
            {cfg.zones.length === 0 && (
              <Typography color="text.secondary" align="center" sx={{ py: 1.5 }}>Brak stref – kliknij „Nowa strefa”.</Typography>
            )}
            {cfg.zones.map((z) => (
              <ListItemButton key={z.id} selected={z.id === selected}
                              onClick={() => { setSelected(z.id); setMode('select') }}
                              sx={{ borderRadius: 2, bgcolor: COLORS.paper2, border: 1,
                                    borderColor: z.id === selected ? 'primary.main' : 'transparent' }}>
                <ListItemIcon sx={{ minWidth: 22 }}>
                  <Box sx={{ width: 12, height: 12, borderRadius: 0.75, bgcolor: ZONE_TYPES[z.type]?.color }} />
                </ListItemIcon>
                <ListItemText
                  primary={z.id}
                  secondary={z.name || ZONE_TYPES[z.type]?.label}
                  sx={{ display: 'flex', alignItems: 'baseline', gap: 1, my: 0, minWidth: 0 }}
                  slotProps={{
                    primary: { sx: { fontFamily: MONO, fontWeight: 700, flex: 'none' } },
                    secondary: { noWrap: true, sx: { fontSize: 12 } },
                  }}
                />
                {z.direction && (
                  <Tooltip title="ma kierunek"><NavigationIcon fontSize="small" sx={{ color: 'text.secondary', ml: 0.5 }} /></Tooltip>
                )}
              </ListItemButton>
            ))}
          </List>

          {zone && (
            <Box sx={{ display: 'grid', gap: 1.5, p: 1.5, borderRadius: 2, border: 1, borderColor: 'divider' }}>
              <Box sx={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 1.5 }}>
                <TextField key={zone.id} size="small" label="Identyfikator" defaultValue={zone.id}
                           slotProps={{ htmlInput: {
                             onBlur: (e) => renameZone(e.target),
                             onKeyDown: (e) => e.key === 'Enter' && e.target.blur(),
                             style: { fontFamily: MONO },
                           } }} />
                <TextField select size="small" label="Typ" value={zone.type}
                           onChange={(e) => updateZone(zone.id, (z) => {
                             z.type = e.target.value
                             if (z.type === 'ignore') z.direction = null   // w strefie wykluczonej nie ma czego sprawdzać
                           })}>
                  {Object.entries(ZONE_TYPES).map(([k, v]) => (
                    <MenuItem key={k} value={k}>
                      <Box component="span" sx={{ width: 10, height: 10, borderRadius: 0.5, bgcolor: v.color, mr: 1, display: 'inline-block' }} />
                      {v.label}
                    </MenuItem>
                  ))}
                </TextField>
              </Box>
              <TextField size="small" label="Nazwa" value={zone.name || ''} placeholder="np. Wlot zachodni – pas lewy"
                         onChange={(e) => updateZone(zone.id, (z) => { z.name = e.target.value })} />
              {zone.type === 'ignore' ? (
                <Alert severity="info" variant="outlined" sx={{ py: 0 }}>
                  Pojazdy wykryte w tej strefie są odrzucane przed analizą – użyj jej na nakładki ekranowe
                  (logo, zegar, reklama) i miejsca, w których model widzi nieistniejące pojazdy.
                </Alert>
              ) : (
                <Box>
                  <Typography variant="caption" color="text.secondary">Dozwolony kierunek</Typography>
                  <Box sx={{ display: 'flex', gap: 1, alignItems: 'center' }}>
                    <Typography variant="body2" sx={{ fontFamily: MONO, flex: 1 }}>
                      {zone.direction ? `(${zone.direction[0]}, ${zone.direction[1]})` : 'brak – bez wykrywania jazdy pod prąd'}
                    </Typography>
                    <Button size="small" variant="outlined" color="inherit" onClick={() => setMode('direction')}>Ustaw</Button>
                    {zone.direction && (
                      <Button size="small" color="inherit" onClick={() => updateZone(zone.id, (z) => { z.direction = null })}>Usuń</Button>
                    )}
                  </Box>
                </Box>
              )}
              <Button variant="outlined" color="error" startIcon={<DeleteOutlineIcon />} onClick={() => removeZone(zone.id)}>
                Usuń strefę
              </Button>
            </Box>
          )}

          <Divider />
          <Typography variant="overline" component="h2" color="text.secondary">Kamera</Typography>
          <TextField size="small" label="Nazwa" value={cfg.name} onChange={(e) => update((c) => { c.name = e.target.value })} />
          <TextField size="small" label="Źródło (link YouTube, URL strumienia lub ścieżka nagrania)" value={cfg.source || ''}
                     onChange={(e) => update((c) => { c.source = e.target.value || null })} />
          <Box sx={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 1.5 }}>
            <TextField size="small" type="number" label="Szerokość geogr." value={loc.lat}
                       onChange={(e) => setCoord('lat', e.target.value)}
                       slotProps={{ htmlInput: { step: 0.0001, min: -90, max: 90 } }} />
            <TextField size="small" type="number" label="Długość geogr." value={loc.lon}
                       onChange={(e) => setCoord('lon', e.target.value)}
                       slotProps={{ htmlInput: { step: 0.0001, min: -180, max: 180 } }} />
          </Box>
          {cfg.notes && (
            <Typography variant="body2" color="text.secondary"
                        sx={{ bgcolor: COLORS.paper2, px: 1.5, py: 1, borderRadius: 2 }}>
              {cfg.notes}
            </Typography>
          )}

          <Box sx={{ display: 'flex', gap: 1, flexWrap: 'wrap' }}>
            <Button variant="contained" startIcon={<SaveIcon />} onClick={save} disabled={!dirty || busy}>Zapisz</Button>
            <Button variant="outlined" color="inherit" startIcon={<UndoIcon />}
                    onClick={() => { setCfg(structuredClone(camera)); setDirty(false); setSelected(null) }} disabled={!dirty || busy}>
              Odrzuć zmiany
            </Button>
          </Box>
        </CardContent>
      </Card>
    </Box>
  )
}
