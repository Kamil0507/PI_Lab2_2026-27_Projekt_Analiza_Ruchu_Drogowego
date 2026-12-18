import { Box, Table, TableBody, TableCell, TableHead, TableRow, Tooltip, Typography } from '@mui/material'
import { COLORS, MONO } from '../theme'

// Macierz relacji wlot → wylot. `od`: {"W_IN>N_OUT": liczba}. Wiersze = wloty, kolumny = wyloty.
// Kolejność pasów z konfiguracji kamery; pasy bez nazwy …_IN/…_OUT (dwukierunkowe) są w obu.
export default function OdMatrix({ od, origins, destinations, stitched, onlyIn, onlyOut }) {
  const counts = od || {}
  const total = Object.values(counts).reduce((a, b) => a + b, 0)
  const max = Math.max(1, ...Object.values(counts))
  const rows = origins.filter((o) => destinations.some((d) => counts[`${o}>${d}`]) || origins.length <= 8)
  const rowSum = (o) => destinations.reduce((s, d) => s + (counts[`${o}>${d}`] || 0), 0)
  const colSum = (d) => origins.reduce((s, o) => s + (counts[`${o}>${d}`] || 0), 0)

  if (!total) {
    return (
      <Typography color="text.secondary" align="center" sx={{ py: 3 }}>
        Brak pełnych przejazdów (wlot i wylot).
      </Typography>
    )
  }
  return (
    <Box>
      <Box sx={{ overflowX: 'auto' }}>
        <Table size="small" sx={{ '& td, & th': { fontFamily: MONO, px: 1 } }}>
          <TableHead>
            <TableRow>
              <TableCell sx={{ color: 'text.secondary' }}>wlot \ wylot</TableCell>
              {destinations.map((d) => <TableCell key={d} align="center">{d}</TableCell>)}
              <TableCell align="center" sx={{ color: 'text.secondary' }}>razem</TableCell>
            </TableRow>
          </TableHead>
          <TableBody>
            {rows.map((o) => (
              <TableRow key={o}>
                <TableCell component="th">{o}</TableCell>
                {destinations.map((d) => {
                  const n = counts[`${o}>${d}`] || 0
                  const share = total ? Math.round((n / total) * 100) : 0
                  return (
                    <Tooltip key={d} title={n ? `${o} → ${d}: ${n} pojazdów (${share}% wszystkich relacji)` : ''}>
                      <TableCell align="center" sx={{
                        bgcolor: n ? `rgba(34, 211, 238, ${0.12 + 0.6 * (n / max)})` : 'transparent',
                        color: n ? COLORS.text : COLORS.line, fontWeight: n === max ? 700 : 400,
                      }}>
                        {n || '·'}
                      </TableCell>
                    </Tooltip>
                  )
                })}
                <TableCell align="center" sx={{ color: 'text.secondary' }}>{rowSum(o)}</TableCell>
              </TableRow>
            ))}
            <TableRow>
              <TableCell sx={{ color: 'text.secondary' }}>razem</TableCell>
              {destinations.map((d) => <TableCell key={d} align="center" sx={{ color: 'text.secondary' }}>{colSum(d)}</TableCell>)}
              <TableCell align="center" sx={{ fontWeight: 700 }}>{total}</TableCell>
            </TableRow>
          </TableBody>
        </Table>
      </Box>
      {(stitched != null || onlyIn != null) && (
        <Typography variant="body2" color="text.secondary" sx={{ mt: 1 }}>
          {stitched != null && <>W tym {stitched} sklejonych przez skrzyżowanie (tor zgubiony w środku). </>}
          {onlyIn != null && <>Niepełne, bez ustalonej relacji: tylko wlot {onlyIn}, tylko wylot {onlyOut}.</>}
        </Typography>
      )}
    </Box>
  )
}

