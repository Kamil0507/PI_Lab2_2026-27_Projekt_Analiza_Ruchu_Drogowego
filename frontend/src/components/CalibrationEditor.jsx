import 'leaflet/dist/leaflet.css'
import { useEffect, useState } from 'react'
import { CircleMarker, MapContainer, Polygon, TileLayer, Tooltip, useMapEvents } from 'react-leaflet'
import {
  Alert, Box, Button, Card, CardContent, CardHeader, Chip, IconButton, List, ListItem, ListItemText, Typography,
} from '@mui/material'
import DeleteOutlineIcon from '@mui/icons-material/DeleteOutlined'
import SaveIcon from '@mui/icons-material/Save'
import { api } from '../api'
import { COLORS, MONO } from '../theme'

const r6 = (v) => Math.round(v * 1e6) / 1e6
const r4 = (v) => Math.round(v * 1e4) / 1e4

// Kalibracja kamery (homografia): pary punkt w kadrze ↔ punkt na mapie, leżące na jezdni.
// Z kalibracją system liczy prędkość w km/h, kolejkę w metrach i pokazuje pojazdy na mapie.
function initialPairs(camera) {
  const h = camera.homography
  return h ? h.image_points.map((img, i) => ({ img, geo: h.geo_points[i] })) : []
}

function MapClicks({ onClick }) {
  useMapEvents({ click: (e) => onClick([r6(e.latlng.lat), r6(e.latlng.lng)]) })
  return null
}

export default function CalibrationEditor({ camera, onSaved, onError, onDirty }) {
  const [pairs, setPairs] = useState(() => initialPairs(camera))
  const [dirty, setDirty] = useState(false)
  const [check, setCheck] = useState(null)
  const [checkError, setCheckError] = useState(null)
  const complete = pairs.filter((p) => p.img && p.geo)
  const center = complete[0]?.geo || (camera.location ? [camera.location.lat, camera.location.lon] : null)

  // sprawdzenie na serwerze: błąd w metrach i strefy przeliczone na mapę
  const key = JSON.stringify(complete)
  useEffect(() => {
    if (complete.length < 4) return undefined
    let off = false
    const t = setTimeout(() => {
      api.checkHomography(camera.camera_id, {
        image_points: complete.map((p) => p.img), geo_points: complete.map((p) => p.geo),
      })
        .then((r) => { if (!off) { setCheck(r); setCheckError(null) } })
        .catch((e) => { if (!off) { setCheck(null); setCheckError(e.message) } })
    }, 300)
    return () => { off = true; clearTimeout(t) }
  }, [key, camera.camera_id]) // eslint-disable-line react-hooks/exhaustive-deps
  const shownCheck = complete.length >= 4 ? check : null

  // niezapisane pary: potwierdzenie przy zmianie zakładki/kamery (App) i przy zamykaniu karty przeglądarki
  useEffect(() => {
    onDirty?.(dirty)
    return () => onDirty?.(false)
  }, [dirty, onDirty])
  useEffect(() => {
    if (!dirty) return undefined
    const h = (e) => { e.preventDefault() }
    window.addEventListener('beforeunload', h)
    return () => window.removeEventListener('beforeunload', h)
  }, [dirty])

  const update = (next) => { setPairs(next); setDirty(true) }
  // klik w kadrze uzupełnia pierwszą parę bez punktu obrazu albo zaczyna nową; tak samo mapa
  const addImage = (pt) => {
    const i = pairs.findIndex((p) => !p.img)
    update(i >= 0 ? pairs.map((p, j) => (j === i ? { ...p, img: pt } : p)) : [...pairs, { img: pt, geo: null }])
  }
  const addGeo = (pt) => {
    const i = pairs.findIndex((p) => !p.geo)
    update(i >= 0 ? pairs.map((p, j) => (j === i ? { ...p, geo: pt } : p)) : [...pairs, { img: null, geo: pt }])
  }
  const onImageClick = (e) => {
    const r = e.currentTarget.getBoundingClientRect()
    addImage([r4((e.clientX - r.left) / r.width), r4((e.clientY - r.top) / r.height)])
  }

  const save = async (homography) => {
    try {
      await api.saveCamera({ ...camera, homography })
      setDirty(false)
      onSaved?.()
    } catch (e) {
      onError?.(`Nie zapisano kalibracji: ${e.message}`)
    }
  }
  const quality = !shownCheck ? null
    : shownCheck.points === 4 ? { color: 'warning', text: 'dokładnie 4 punkty – błąd zawsze 0, dodaj kolejne, żeby go zmierzyć' }
      : shownCheck.max_m <= 1 ? { color: 'success', text: 'dobra' }
        : shownCheck.max_m <= 3 ? { color: 'warning', text: 'przeciętna – sprawdź punkty z największym rozjazdem' }
          : { color: 'error', text: 'zła – któraś para nie pasuje' }

  return (
    <Box sx={{ display: 'grid', gap: 2, gridTemplateColumns: { xs: '1fr', lg: 'minmax(0, 3fr) minmax(0, 2fr)' } }}>
      <Card>
        <CardHeader title="Kalibracja kamery – kadr"
          subheader="Klikaj punkty leżące na jezdni: narożniki przejść dla pieszych, końce linii, krawędzie wysepek" />
        <CardContent>
          <Box sx={{ position: 'relative', cursor: 'crosshair', lineHeight: 0 }} onClick={onImageClick}>
            <img src={api.snapshotUrl(camera.camera_id)} alt="Klatka referencyjna" style={{ width: '100%' }} />
            {pairs.map((p, i) => p.img && (
              <Box key={i} sx={{
                position: 'absolute', left: `${p.img[0] * 100}%`, top: `${p.img[1] * 100}%`, transform: 'translate(-50%, -50%)',
                width: 18, height: 18, borderRadius: '50%', bgcolor: p.geo ? COLORS.cyan : COLORS.amber, color: '#000',
                fontSize: 11, fontWeight: 700, display: 'grid', placeItems: 'center', pointerEvents: 'none',
              }}>{i + 1}</Box>
            ))}
          </Box>
        </CardContent>
      </Card>

      <Card>
        <CardHeader title="Mapa" subheader="Ten sam punkt na mapie (powiększ do najbliższego widoku)" />
        <CardContent>
          {center ? (
            <MapContainer center={center} zoom={19} maxZoom={19} style={{ height: 380, borderRadius: 8 }}>
              <TileLayer maxZoom={19}
                attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>'
                url="https://tile.openstreetmap.org/{z}/{x}/{y}.png" />
              <MapClicks onClick={addGeo} />
              {shownCheck?.zones?.map((z) => (
                <Polygon key={z.id} positions={z.polygon}
                  pathOptions={{ color: z.type === 'lane' ? COLORS.cyan : COLORS.amber, weight: 2, fillOpacity: 0.15 }}>
                  <Tooltip>{z.id}</Tooltip>
                </Polygon>
              ))}
              {pairs.map((p, i) => p.geo && (
                <CircleMarker key={i} center={p.geo} radius={7}
                  pathOptions={{ color: '#000', weight: 1, fillColor: p.img ? COLORS.cyan : COLORS.amber, fillOpacity: 1 }}>
                  <Tooltip permanent direction="top" offset={[0, -6]}>{i + 1}</Tooltip>
                </CircleMarker>
              ))}
            </MapContainer>
          ) : (
            <Alert severity="info" variant="outlined">Kamera nie ma lokalizacji – uzupełnij ją w konfiguracji.</Alert>
          )}

          <Box sx={{ mt: 2, display: 'flex', gap: 1, flexWrap: 'wrap', alignItems: 'center' }}>
            <Chip size="small" label={`pary: ${complete.length}`} />
            {shownCheck && <Chip size="small" color={quality.color}
              label={`błąd: śr. ${shownCheck.mean_m} m, maks. ${shownCheck.max_m} m – ${quality.text}`} />}
            {complete.length > 0 && complete.length < 4 && <Chip size="small" color="warning" label="potrzeba min. 4 par (zalecane 6–10)" />}
          </Box>
          {checkError && complete.length >= 4 && <Alert severity="error" variant="outlined" sx={{ mt: 1 }}>{checkError}</Alert>}

          <List dense sx={{ maxHeight: 220, overflow: 'auto', mt: 1 }}>
            {pairs.map((p, i) => (
              <ListItem key={i} disableGutters divider
                secondaryAction={<IconButton edge="end" size="small" aria-label={`Usuń parę ${i + 1}`}
                  onClick={() => update(pairs.filter((_, j) => j !== i))}><DeleteOutlineIcon fontSize="small" /></IconButton>}>
                <ListItemText primary={`${i + 1}. kadr ${p.img ? p.img.join(', ') : '— kliknij w kadrze'}`}
                  secondary={`mapa ${p.geo ? p.geo.join(', ') : '— kliknij na mapie'}`}
                  slotProps={{ primary: { sx: { fontFamily: MONO, fontSize: 12 } }, secondary: { sx: { fontFamily: MONO, fontSize: 12 } } }} />
              </ListItem>
            ))}
          </List>

          <Box sx={{ display: 'flex', gap: 1, mt: 1 }}>
            <Button variant="contained" startIcon={<SaveIcon />} disabled={!dirty || complete.length < 4 || !!checkError}
              onClick={() => save({ image_points: complete.map((p) => p.img), geo_points: complete.map((p) => p.geo) })}>
              Zapisz kalibrację
            </Button>
            {camera.homography && (
              <Button color="error" onClick={() => {
                // nieodwracalne: kamera wraca do px/s i znika z mapy pozycji pojazdów
                if (!window.confirm('Usunąć kalibrację tej kamery? Prędkości wrócą do px/s, a pojazdy znikną z mapy.')) return
                setPairs([])
                save(null)
              }}>Usuń kalibrację</Button>
            )}
          </Box>
          <Typography variant="body2" color="text.secondary" sx={{ mt: 1.5 }}>
            Punkty rozłóż po całym obserwowanym obszarze jezdni – nie na jednej prostej i nie na obiektach nad
            ziemią (słupy, dachy). Strefy kamery przeliczone na mapę powinny leżeć na właściwych jezdniach.
          </Typography>
        </CardContent>
      </Card>
    </Box>
  )
}
